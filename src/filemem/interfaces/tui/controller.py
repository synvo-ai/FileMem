"""UI-thread controller: chat state, submissions and streamed events."""

import os
import queue
import time
import uuid
from filemem.errors import FileMemError
from filemem.interfaces.text import safe_text
from filemem.core.security import absolute
from filemem.providers.reasoning import options as reasoning_options
from filemem.interfaces.tui.input import Editor
from filemem.interfaces.tui.state import ViewState
from filemem.interfaces.tui import markdown
from filemem.interfaces.tui.messages import describe, details, index_summary, short as _short
from filemem.interfaces.tui.text import COMMANDS, HELP, cell_width, flow, wrap
from filemem.interfaces.tui.worker import Worker


def _common_prefix(values):
    return os.path.commonprefix(values) if values else ""


class Controller:
    """No curses or filesystem access in event handling; worker owns all I/O."""

    def __init__(self, client, clock=time.monotonic):
        self.worker = Worker(client)
        self.clock = clock
        self.state = ViewState()
        self.editor = Editor()
        self.session = uuid.uuid4().hex
        self.serial = 0
        self.active: tuple[int, str, float] | None = None
        self.active_session = None
        self.detached = False
        self.exit_requested = False
        self.form: list[Editor] | None = None
        self.form_focus = 0
        self.confirmation: tuple[str, str] | None = None
        self.confirmation_source = ""
        self.post_refresh = False
        self._cached_chat = None
        self._cached_evidence = None
        self.mouse = True
        self.hint = ""
        self._completion_request = 0
        self._completion_text = None
        self.message(
            "FileMem",
            "Ask a question about your files. /search finds passages without a model; "
            "/help lists everything.",
        )
        self.schedule("connect")

    def message(self, who: str, text: str):
        self.state.messages.append((who, safe_text(text)[:32000]))
        self.state.messages[:] = self.state.messages[-60:]
        # Bound total rendering/history memory, not just message count.
        while sum(len(text) for _, text in self.state.messages) > 100000:
            self.state.messages.pop(0)
        self.state.revision += 1

    def schedule(self, operation: str, **args) -> bool:
        if self.active:
            self.message(
                "Notice",
                "Still working on the last message. Press Enter again when it is done.",
            )
            return False
        self.serial += 1
        self.active = (self.serial, operation, self.clock())
        self.active_session = args.get("session") if operation == "ask" else None
        self.detached = False
        self.state.status = {
            "ask": "Waiting for agent",
            "connect": "Connecting",
            "search": "Searching",
            "index": "Indexing",
            "add": "Adding folder",
            "snapshot": "Refreshing",
        }.get(operation, operation.capitalize())
        if operation in {
            "ask",
            "search",
            "connect",
            "configure",
            "privacy",
            "add",
            "index",
        }:
            self.state.evidence = []
            self.state.draft = ""
            self.state.revision += 1
        self.worker.submit(self.serial, operation, args)
        return True

    def poll(self) -> bool:
        changed = False
        # Drain a bounded batch each frame; don't render once per token.
        for _ in range(64):
            if not self._poll_one():
                break
            changed = True
        return changed

    def _poll_one(self) -> bool:
        try:
            result = self.worker.results.get_nowait()
        except queue.Empty:
            return False
        if result.operation == "job_watch":
            job, root = result.result["job"], result.result["root"]
            if job.get("state") == "completed":
                self.message("Files", index_summary(job.get("result"), root))
            elif job.get("state") == "failed":
                self.message("Error", f"Reading {_short(root)} failed: {job.get('error') or 'unknown error'}")
            else:
                self.message("Files", f"Reading {_short(root)} stopped ({job.get('state')}).")
            if not self.active:
                self.schedule("snapshot")
            return True
        if result.operation == "folders":
            self._finish_completion(result.id, result.result or [])
            return True
        if not self.active or result.id != self.active[0]:
            return False
        if result.event is not None:
            if not self.detached:
                event = result.event
                if event["type"] == "delta":
                    self.state.draft = (self.state.draft + event["text"])[:32000]
                    self.state.status = "Streaming draft · citations pending"
                elif event["type"] == "evidence":
                    self.state.evidence = event["items"][:20]
                elif event["type"] == "progress":
                    self.state.status = event["message"]
                    if event.get("warning") and event.get("retry") == 1:
                        self.message(
                            "Notice",
                            "Model request interrupted; retrying automatically (up to 3 retries). "
                            "Duplicate provider charges are possible. " + event.get("reason", ""),
                        )
                elif event["type"] == "tool":
                    # Activity is display metadata, never a citation.
                    summary = event.get("summary") or event.get("name") or "tool"
                    self.message("Step", "→ " + str(summary))
                elif event["type"] == "draft_reset":
                    self.state.draft = ""
                    self.state.status = event["message"]
                self.state.revision += 1
            return True
        if result.operation != "snapshot":
            self.state.last_seconds = self.clock() - self.active[2]
        self.active = None
        self.state.status = "Ready"
        had_draft = bool(self.state.draft)
        self.state.draft = ""
        self.state.revision += 1
        if self.detached:
            self.detached = False
            self.message(
                "Notice",
                "Detached operation finished; its output was discarded. No automatic retry.",
            )
            self.state.status = "Refresh needed"
            return True
        if result.error:
            self.state.evidence = []
            self.state.status = "Request failed"
            self.message("Error", result.error)
            if had_draft:
                self.message(
                    "Draft discarded",
                    "The draft above did not pass the final checks; do not rely on it.",
                )
            request = result.permission_request
            if (
                isinstance(request, dict)
                and request.get("kind") == "disclosure"
                and isinstance(request.get("subject"), str)
                and isinstance(request.get("destination"), str)
            ):
                self.confirmation = (request["subject"], request["destination"])
                self.confirmation_source = request.get("source_path", "")
                self.message(
                    "Privacy",
                    "This needs your approval to send data to the online model. Y allows, N or Esc "
                    "declines. Then send your question again.",
                )
            elif result.error_code == "stale_evidence":
                self.message(
                    "Notice",
                    "Some files changed during the answer. Use /new and ask again.",
                )
            elif result.error_code == "permission_denied":
                self.message(
                    "Privacy",
                    "FileMem may not read that. Check /sources, or add the folder with /add FOLDER.",
                )
            elif "disclosure" in result.error or "approval" in result.error:
                self.message(
                    "Privacy",
                    "The online model needs your approval first. /privacy shows what can be sent; "
                    "/approve queries, /approve memories or /approve #N allows it.",
                )
            self.post_refresh = False
            return True
        payload = result.result
        operation = result.operation
        if operation in {"connect", "snapshot"}:
            first = not self.state.snapshot
            self.state.snapshot = payload
            if first and payload["status"].get("setup_required"):
                self.message(
                    "Setup",
                    "No model yet, so only /search works. Run filemem setup, or /config here.",
                )
            if first and not payload["status"].get("sources"):
                self.message("Setup", "No folders yet. Add one: /add ~/Documents")
        elif operation == "ask":
            self.state.snapshot["session_retained"] = payload.get(
                "session_retained", False
            )
            self.message("FileMem", payload["answer"])
            self.state.evidence = payload.get("citations", [])[:20]
            self.message("Checked", payload.get("validation", ""))
            if payload.get("status") == "no_matching_evidence":
                self.message(
                    "Notice",
                    "Nothing matching was found in your files, so this answer does not come from them.",
                )
        elif operation == "session_show":
            self.session = payload["session"]
            self.state.messages.clear()
            self.state.evidence.clear()
            self.state.snapshot["session_retained"] = payload["retained"]
            for message in payload["history"]:
                self.message(
                    "You" if message["role"] == "user" else "FileMem", message["content"]
                )
            self.message(
                "Notice",
                "Conversation restored. Evidence is revalidated on use; no interrupted request was replayed.",
            )
        elif operation == "session_save":
            self.state.snapshot["session_retained"] = True
            self.message(
                "Privacy",
                "Chat saved to protected local state with configured expiry. Not encrypted by FileMem.",
            )
        elif operation == "search":
            self.state.evidence = payload.get("hits", [])[:20]
            count = len(self.state.evidence)
            self.message(
                "Search",
                f"Found {count} matching passage{'s' if count != 1 else ''}; they are listed under SOURCES (F2)."
                if count else "No passage matches those words. Try other words, or ask a question.",
            )
        elif operation == "config":
            config = payload
            self.form = []
            for key in ("base_url", "model", "api_key_env"):
                editor = Editor(limit=500)
                editor.set(config.get("models.answering." + key, ""))
                self.form.append(editor)
            self.form_focus = 0
        else:
            if operation == "privacy" and isinstance(payload, dict):
                self.state.snapshot["privacy"] = payload
            if operation == "add" and isinstance(payload, dict) and payload.get("job_id"):
                self.worker.watch_job(payload["job_id"], payload.get("root", ""))
            self.message(*(describe(operation, payload, self.state.snapshot)
                           or details(operation, payload)))
        self.state.revision += 1
        if self.post_refresh:
            self.post_refresh = False
            self.schedule("snapshot")
        return True

    def submit(self):
        text = self.editor.text.strip()
        if not text:
            return
        command, _, argument = text.partition(" ")
        if command in {"/exit", "/quit"}:
            self.exit_requested = True
            return
        if command == "/help":
            self.message("Help", HELP)
            self.editor.set("")
            return
        if command == "/cancel":
            self.cancel()
            self.editor.set("")
            return
        if command == "/new":
            self.new_chat()
            self.editor.set("")
            return
        if command == "/mouse":
            choice = argument.strip()
            if choice not in {"on", "off"}:
                self.message("Notice", "Use /mouse on (scroll with the wheel) or /mouse off "
                             "(select text with the mouse as usual).")
            else:
                self.mouse = choice == "on"
                self.message("Notice", "Mouse wheel scrolling on. Hold Shift to select text."
                             if self.mouse else "Mouse off: select text as usual; PgUp/PgDn scroll.")
            self.editor.set("")
            return
        if command == "/thinking":
            self.change_thinking(argument.strip() or None)
            self.editor.set("")
            return
        if self.active:
            notice = ("Notice", "Still working on the last message. Press Enter again when it is done.")
            if getattr(self, "_busy_notice_operation", None) != self.active[0]:
                self.message(*notice)
                self._busy_notice_operation = self.active[0]
            return
        args = {}
        if command == "/stream":
            if argument.strip() not in {"on", "off"}:
                self.message("Notice", "Use /stream on or /stream off (tool-calling mode).")
                return
            self.post_refresh = True
            self.editor.set("")
            self.schedule("configure", values={"models.answering.stream": argument.strip() == "on"})
            return
        if command == "/save" and argument.strip() != "confirm":
            self.message(
                "Privacy",
                "Saving keeps this chat on this computer until it expires. Type /save confirm to keep it.",
            )
            self.editor.set("")
            return
        if command == "/approve":
            privacy = self.state.snapshot.get("privacy", {})
            endpoint = privacy.get("endpoint")
            if argument.strip().startswith("#"):
                sources = [s for s in privacy.get("sources", []) if s.get("active")]
                try:
                    index = int(argument.strip()[1:]) - 1
                    if index < 0:
                        raise ValueError
                    argument = sources[index]["id"]
                except (ValueError, IndexError):
                    self.message(
                        "Privacy",
                        "Unknown source number. Use /privacy to refresh the source list.",
                    )
                    return
            if not endpoint or not argument.strip():
                self.message(
                    "Privacy",
                    "Use /privacy first, then /approve queries|memories|SOURCE_ID.",
                )
            elif privacy.get("local_connection"):
                self.message(
                    "Privacy",
                    "The model runs on this computer, so nothing needs approval.",
                )
            else:
                self.confirmation = (argument.strip(), endpoint)
                self.confirmation_source = ""
            self.editor.set("")
            return
        if command == "/jobs":
            operation = "job_show" if argument.strip() else "job_list"
            if argument.strip():
                args = {"job_id": argument.strip()}
        elif command == "/recovery" and argument.strip():
            operation, args = "recovery_show", {"decision_id": argument.strip()}
        elif command == "/sessions":
            operation = "session_list"
        elif command == "/resume" and argument.strip():
            operation, args = "session_show", {"session_id": argument.strip()}
        elif command == "/save":
            operation, args = "session_save", {"session_id": self.session}
        elif command in {"/search", "/search-catalog", "/add", "/remember"}:
            if not argument.strip():
                self.message("Notice", {
                    "/add": "Which folder? For example /add ~/Documents (Tab completes the path).",
                    "/search": "What to look for? For example /search lease end date",
                    "/search-catalog": "Which file name? For example /search-catalog invoice",
                    "/remember": "What should FileMem remember? For example /remember My car is a 2019 Civic",
                }[command])
                self.editor.set(command + " ")
                return
            operation = command[1:]
            key = {"search": "query", "search-catalog": "query", "add": "path", "remember": "text"}[operation]
            args[key] = (
                str(absolute(argument.strip())) if key == "path" else argument.strip()
            )
            if operation == "add":
                args["wait"] = False
        elif command in {
            "/catalog",
            "/sources",
            "/index",
            "/privacy",
            "/memory",
            "/config",
            "/reconnect",
            "/local-only",
        }:
            operation = {
                "/memory": "memories",
                "/reconnect": "connect",
                "/local-only": "privacy",
                "/index": "schedule_index",
            }.get(command, command[1:])
            if command == "/local-only":
                args["local_only"] = True
        elif text.startswith("/"):
            self.message("Error", "Unknown command. Use /help.")
            return
        else:
            operation, args = "ask", {"question": text, "session": self.session}
        self.message("You", text)
        self.editor.set("")
        self.post_refresh = (
            operation in {"add", "schedule_index", "remember", "ask"}
            or command == "/local-only"
        )
        self.schedule(operation, **args)

    def complete(self):
        """Tab: complete a command name, or the folder path after /add."""
        text = self.editor.text
        if text.startswith("/") and " " not in text:
            matches = [name for name in COMMANDS if name.startswith(text)]
            common = _common_prefix(matches)
            if len(matches) == 1:
                self.editor.set(matches[0] + " ")
            elif len(common) > len(text):
                self.editor.set(common)
            self.hint = "  ".join(matches) if len(matches) > 1 else ""
            return
        if text.startswith("/add "):
            self._completion_request += 1
            self._completion_text = text
            self.worker.list_folders(self._completion_request, text[5:].lstrip())

    def _finish_completion(self, request, matches):
        if request != self._completion_request or self.editor.text != self._completion_text:
            return  # The user kept typing; this answer is stale.
        typed = self.editor.text[5:].lstrip()
        common = _common_prefix(matches)
        if len(common) > len(typed):
            self.editor.set("/add " + common)
        if not matches:
            self.hint = "No folder matches. Type a full path such as ~/Documents"
        elif len(matches) > 1:
            names = [match.rstrip("/").rpartition("/")[2] + "/" for match in matches]
            self.hint = "  ".join(names)
        else:
            self.hint = "Tab again for its subfolders · Enter adds it"
        self.state.revision += 1

    def new_chat(self):
        self.session = uuid.uuid4().hex
        self.state.snapshot.pop("session_retained", None)
        self.state.messages.clear()
        self.state.evidence.clear()
        self.state.draft = ""
        if self.active:
            self.detached = True
        self.message(
            "FileMem",
            "New conversation.",
        )

    def detach(self):
        if self.active:
            self.detached = True
            self.state.evidence.clear()
            self.state.draft = ""
            self.message(
                "Notice",
                "Stopped waiting. FileMem still finishes that answer in the background; "
                "your next message is sent after it. Ctrl+X cancels it instead.",
            )

    def change_thinking(self, choice=None):
        if self.active:
            self.message(
                "Notice",
                "Wait for the active request before changing thinking. Your next-message draft is preserved.",
            )
            return
        settings = self.state.snapshot.get("config", {})
        try:
            allowed = reasoning_options(settings)
            if len(allowed) == 1:
                self.message(
                    "Notice",
                    "Thinking uses provider default. Configure models.answering.reasoning_mode as effort or chat_template only if your server supports it. Effort levels are set in models.answering.reasoning_levels.",
                )
                return
            current = settings.get("models.answering.reasoning_effort", "default")
            choice = choice or allowed[(allowed.index(current) + 1) % len(allowed)]
            if choice not in allowed:
                raise FileMemError("Choose: " + ", ".join(allowed))
            self.post_refresh = True
            self.schedule(
                "configure", values={"models.answering.reasoning_effort": choice}
            )
        except (FileMemError, ValueError) as exc:
            self.message("Error", str(exc))

    def cancel(self):
        if self.active and self.active[1] == "ask":
            self.worker.cancel(self.active[0], self.active_session or self.session)
        else:
            self.message("Notice", "No active answer to cancel in this conversation.")

    def chat_rows(
        self, width: int, right_align_users: bool = False
    ) -> list[tuple[str, str]]:
        """Style from message metadata, never from untrusted body text."""
        key = (tuple(self.state.messages), width, right_align_users)
        if self._cached_chat is None or self._cached_chat[0] != key:
            lines = []
            for who, text in self.state.messages:
                if who == "You" and right_align_users:
                    # Align the block, not each line; preserve pasted indentation.
                    body = wrap(text, max(3, width * 65 // 100))
                    title = "● " + who
                    block_width = max(
                        cell_width(title), *(cell_width(line) for line in body)
                    )
                    indent = " " * max(0, width - block_width)
                    lines.append((indent + title, "user"))
                    lines.extend((indent + line, "normal") for line in body)
                    lines.append(("", "normal"))
                    continue
                if who == "Step":
                    lines.extend((line, "muted") for line in flow(text, width))
                    continue
                style = {
                    "You": "user",
                    "FileMem": "assistant",
                    "Error": "error",
                    "Privacy": "warning",
                    "Notice": "warning",
                    "Step": "muted",
                }.get(who, "accent")
                lines.extend((line, style) for line in flow("● " + who, width))
                if who == "FileMem":
                    lines.extend(markdown.rows(text, width))
                    lines.append(("", "normal"))
                else:
                    lines.extend((line, "normal") for line in flow(text + "\n", width))
            self._cached_chat = (key, lines)
        if self.state.draft:
            return (
                self._cached_chat[1]
                + [
                    (line, "warning")
                    for line in flow("○ FileMem · draft, not checked yet", width)
                ]
                + [(line, "normal") for line in flow(self.state.draft, width)]
            )
        return self._cached_chat[1]

    def evidence_rows(self, width: int, selected: int | None = None) -> list[tuple[str, str]]:
        privacy = self.state.snapshot.get("privacy", {})
        key = (
            tuple(id(item) for item in self.state.evidence),
            tuple(sorted(self.state.evidence_expanded.items())),
            width,
            selected,
            id(privacy),
        )
        if self._cached_evidence is None or self._cached_evidence[0] != key:
            lines = []
            for index, item in enumerate(self.state.evidence):
                label = item.get("label", index + 1)
                expanded = self.state.evidence_expanded.get(index) == id(item)
                path = _short(item.get("path", ""))
                name, folder = path.rpartition("/")[2], path.rpartition("/")[0]
                where = ("file details" if item.get("kind") == "metadata"
                         else item.get("locator") or
                         f"lines {item.get('start_line', '?')}–{item.get('end_line', '?')}")
                style = "focus" if selected == index else "accent"
                lines.extend((line, style) for line in flow(
                    f"{'▾' if expanded else '▸'} [{label}] {name}", width))
                lines.extend((line, "muted") for line in flow(f"  {where} · {folder or '.'}", width))
                text = " ".join(str(item.get("text", "")).split())
                if expanded:
                    lines.extend((line, "normal") for line in flow(str(item.get("text", "")), width))
                elif text:
                    lines.extend((line, "normal") for line in flow(
                        "  " + (text if len(text) <= 2 * width else text[:2 * width - 3] + "…"), width))
                lines.append(("", "normal"))
            if not lines:
                local = privacy.get("local_connection")
                lines = [(line, "muted") for line in wrap(
                    "Sources of the answer appear here.\n\nFOLDERS", width)]
                active = [s for s in privacy.get("sources", []) if s.get("active")]
                for number, source in enumerate(active, 1):
                    lines.extend((line, "accent") for line in wrap(
                        f"#{number} {_short(source.get('root', source['id']))}", width))
                    if local is False:
                        allowed = source.get("approved_destination") == privacy.get("endpoint")
                        lines.extend(
                            (line, "muted" if allowed else "warning")
                            for line in wrap("  sent to the model" if allowed
                                             else "  not sent: /approve #%d" % number, width))
                if not active:
                    lines.extend((line, "muted") for line in wrap("none yet: /add FOLDER", width))
            self._cached_evidence = (key, lines)
        return self._cached_evidence[1]

    def toggle_evidence(self, index: int) -> None:
        if not 0 <= index < len(self.state.evidence):
            return
        item = self.state.evidence[index]
        if self.state.evidence_expanded.get(index) == id(item):
            self.state.evidence_expanded.pop(index, None)
        else:
            self.state.evidence_expanded[index] = id(item)
        self.state.revision += 1

    def close(self):
        self.worker.close()
