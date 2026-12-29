"""Owner chat sessions and externally driven (Pi) agent runs."""

import json
import re
import threading
import time
import uuid
from filemem.errors import FileMemError
from filemem.core import session_store
from filemem.app.limits import MAX_CONCURRENT_RUNS, MAX_RESIDENT_SESSIONS


class SessionUseCases:
    """Owner chat sessions and externally driven (Pi) agent runs."""

    def acquire_run_slot(self):
        """Reserve one of the concurrent answers, first reclaiming abandoned ones."""
        if self.run_slots.acquire(blocking=False):
            return
        with self.lock:
            self._expire_agent_runs()
        if not self.run_slots.acquire(blocking=False):
            raise FileMemError(
                f"{MAX_CONCURRENT_RUNS} answers already running; retry later.", "overloaded", 1)

    def cancel_all_runs(self):
        """Ask every active answer to stop at its next check."""
        with self.lock:
            for _, cancelled in self.active_runs.values():
                cancelled.set()

    def make_room_for_session(self, session_id):
        """Drop the longest unused session from memory when too many are open."""
        if session_id in self.sessions or len(self.sessions) < MAX_RESIDENT_SESSIONS:
            return
        idle = [key for key, value in self.sessions.items() if not value.get("busy")]
        if not idle:
            raise FileMemError("All resident sessions are busy; close or cancel one.")
        self.sessions.pop(min(idle, key=lambda key: self.sessions[key].get("last_activity", 0)))

    def _expire_agent_runs(self):
        """Release abandoned owner-only Pi runs after their FileMem budget expires."""
        now = time.monotonic()
        for run_id, record in list(self.agent_runs.items()):
            run = record["run"]
            if now < run.deadline:
                continue
            run.cancelled.set()
            run.media_decode_cache.clear()
            self.active_runs.pop(run.id, None)
            if not record["released"]:
                record["released"] = True
                self.run_slots.release()
            self.agent_runs.pop(run_id, None)

    def agent_run_start(self, question: str, source_id: str | None = None):
        """Start one Pi-controlled run whose tools execute through AgentRun."""
        from filemem.agent.run import AgentRun
        from filemem.agent.messages import facade_enabled
        if source_id is not None:
            if not isinstance(source_id, str) or not source_id:
                raise FileMemError("source_id must be a non-empty string.", "invalid_tool", 2)
            self._source(source_id)
        with self.lock:
            self._expire_agent_runs()
            if not facade_enabled(self.store.settings()):
                raise FileMemError(
                    "Pi integration requires FileMem's bounded facade tool surface.",
                    "unsupported", 6,
                )
            self.acquire_run_slot()
            run = None
            try:
                run = AgentRun(self, question, None)
                run_id = uuid.uuid4().hex
                self.agent_runs[run_id] = {
                    "run": run, "source_id": source_id, "released": False,
                    "tool_lock": threading.Lock(),
                }
                return {
                    "run_id": run_id,
                    "question": question,
                    "source_id": source_id,
                    "system_prompt": (
                        run.messages[0]["content"]
                        + "\n\nPi adapter mapping: call each facade tool as `filemem_<name>`. "
                        + "Put its JSON object arguments in the tool's `arguments_json` string. "
                        + "The schemas below use the underlying FileMem name without the `filemem_` prefix."
                    ),
                    "tools": run.model_tools,
                    "pi_tool_prefix": "filemem_",
                    "budget": run.budget_status(),
                    "authority": "FileMem executes every tool and validates final publication.",
                }
            except Exception:
                if run is not None:
                    run.cancelled.set()
                    run.media_decode_cache.clear()
                    self.active_runs.pop(run.id, None)
                self.run_slots.release()
                raise

    def agent_run_tool(self, run_id: str, name: str, arguments: dict):
        """Execute a Pi-selected facade tool inside its live FileMem AgentRun."""
        from filemem.harness.contracts import ToolCall
        if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise FileMemError("Invalid Pi run id.", "invalid_tool", 2)
        if not isinstance(arguments, dict):
            raise FileMemError("Tool arguments must be an object.", "invalid_tool", 2)
        with self.lock:
            self._expire_agent_runs()
            record = self.agent_runs.get(run_id)
            if record is None:
                raise FileMemError("Pi run expired or is unavailable.", "session_unavailable", 1)
        with record["tool_lock"]:
            with self.lock:
                if self.agent_runs.get(run_id) is not record:
                    raise FileMemError("Pi run expired or is unavailable.", "session_unavailable", 1)
                run = record["run"]
                approved_tools = {
                    item.get("function", {}).get("name")
                    for item in run.model_tools
                    if isinstance(item, dict)
                }
                if name not in approved_tools:
                    raise FileMemError("Tool is not part of this run's FileMem facade.", "invalid_tool", 2)
                source_id = record["source_id"]
                args = dict(arguments)
                source_bound_tools = {
                    "search", "grep", "read", "parse_document", "transcribe_audio",
                    "analyze_set", "caption_video_sparse", "screen_video_candidates",
                    "caption_video_dense", "caption_video_query",
                }
                if source_id is not None and name in source_bound_tools:
                    if "source_id" in args and args["source_id"] != source_id:
                        raise FileMemError("Tool source is outside this Pi run's bound source.", "access_denied", 4)
                    # Result-ref reads inherit the source bindings of the evidence
                    # already recorded in this run; the facade rejects source_id
                    # in that mutually exclusive argument mode.
                    if name == "read" and "result_ref" in args:
                        args.pop("source_id", None)
                    else:
                        args["source_id"] = source_id
                run.check(rehash=True)
                result = run.execute(ToolCall(
                    uuid.uuid4().hex,
                    name,
                    json.dumps(args, ensure_ascii=False, separators=(",", ":")),
                ))
                return {"result": result, "budget": run.budget_status(), "trace": run.trace[-1:]}

    def agent_run_finish(self, run_id: str, answer: str):
        """Submit Pi's candidate through FileMem's normal answer gates/publication."""
        from filemem.errors import FileMemError

        if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise FileMemError("Invalid Pi run id.", "invalid_tool", 2)
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 20000:
            raise FileMemError("Answer must contain 1–20000 characters.", "invalid_tool", 2)
        with self.lock:
            self._expire_agent_runs()
            record = self.agent_runs.get(run_id)
            if record is None:
                raise FileMemError("Pi run expired or is unavailable.", "session_unavailable", 1)
            run = record["run"]

        class PiCandidateStrategy:
            id = "pi_external_loop"
            external_client = True

            def run(self, _messages, _services):
                yield {"type": "candidate", "answer": answer}

        record["tool_lock"].acquire()
        try:
            with self.lock:
                if self.agent_runs.get(run_id) is not record:
                    raise FileMemError("Pi run expired or is unavailable.", "session_unavailable", 1)
            for event in run.events(PiCandidateStrategy(), False):
                if event.get("type") == "final":
                    return event["result"]
            raise FileMemError("Pi ended without a publishable answer.", "provider_error", 1)
        finally:
            with self.lock:
                self.agent_runs.pop(run_id, None)
                if not record["released"]:
                    record["released"] = True
                    self.run_slots.release()
            record["tool_lock"].release()

    def agent_run_abort(self, run_id: str):
        """Cancel and release a Pi run abandoned by its client."""
        if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise FileMemError("Invalid Pi run id.", "invalid_tool", 2)
        with self.lock:
            record = self.agent_runs.pop(run_id, None)
            if record is None:
                return {"run_id": run_id, "state": "closed"}
            run = record["run"]
            run.cancelled.set()
            run.media_decode_cache.clear()
            self.active_runs.pop(run.id, None)
            if not record["released"]:
                record["released"] = True
                self.run_slots.release()
            return {"run_id": run_id, "state": "cancelled"}

    def expire_sessions(self):
        """Delete expired saved content and cancel affected work atomically."""
        with self.lock:
            self._expire_agent_runs()
            with self.store.db:
                count = session_store.prune(self)
            self.result_objects.collect(self.store.db)
            return count

    def load_session(self, session_id):
        with self.lock, self.store.db:
            session_store.prune(self)
            if session_id in self.sessions:
                return self.sessions[session_id]
            row = self.store.db.execute(
                "SELECT payload FROM retained_sessions WHERE id=?", (session_id,)
            ).fetchone()
            if row is None:
                if self.store.db.execute(
                    "SELECT 1 FROM session_ids WHERE id=?", (session_id,)
                ).fetchone():
                    raise FileMemError(
                        "Session ended, expired or was invalidated; start a new chat with a new ID.",
                        "session_unavailable",
                        1,
                    )
                return {}
            restored = session_store.decode(row[0], self.result_objects)
            if restored.get("policy_revision") != self.store.revision():
                raise FileMemError(
                    "Saved session was invalidated by a data/access change; start a new chat. Its stored content remains until expiry or deletion.",
                    "session_unavailable",
                    1,
                )
            session_store.validate(self, restored)
            return restored

    def save_session(self, session_id):
        with self.lock, self.store.db:
            session = self.sessions[session_id]
            session["last_activity"] = time.time()
            if not session.get("retained"):
                return
            if (
                not self.store.db.execute(
                    "SELECT 1 FROM retained_sessions WHERE id=?", (session_id,)
                ).fetchone()
                and self.store.db.execute(
                    "SELECT count(*) FROM retained_sessions"
                ).fetchone()[0]
                >= 500
            ):
                raise FileMemError(
                    "Saved session quota reached (500); delete or expire old sessions.",
                    "budget_exhausted",
                    1,
                )
            session["policy_revision"] = self.store.revision()
            raw = session_store.encode(session, self.result_objects)
            expiry = (
                time.time() + self.store.settings()["sessions.retention_days"] * 86400
            )
            self.store.db.execute(
                "INSERT INTO retained_sessions VALUES(?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at, expires_at=excluded.expires_at",
                (session_id, raw, time.time(), expiry),
            )

    def session_list(self):
        with self.lock, self.store.db:
            session_store.prune(self)
            return {
                "sessions": [
                    dict(row)
                    for row in self.store.db.execute(
                        "SELECT id, updated_at, expires_at FROM retained_sessions ORDER BY updated_at DESC"
                    )
                ],
                "resident": len(self.sessions),
            }

    def session_show(self, session_id: str):
        with self.lock:
            session = self.load_session(session_id)
            if not session:
                raise FileMemError(
                    "Session missing or expired.", "session_unavailable", 1
                )
            session_store.validate(self, session)
            return {
                "session": session_id,
                "history": session.get("history", []),
                "retained": session.get("retained", False),
            }

    def session_save(self, session_id: str):
        with self.lock:
            if session_id not in self.sessions or self.sessions[session_id].get("busy"):
                raise FileMemError("Select an idle resident session.")
            session_store.validate(self, self.sessions[session_id])
            previous = self.sessions[session_id].get("retained", False)
            self.sessions[session_id]["retained"] = True
            try:
                self.save_session(session_id)
            except Exception:
                self.sessions[session_id]["retained"] = previous
                raise
            return {"session": session_id, "retained": True}

    def session_close(self, session_id: str, delete: bool = False):
        with self.lock:
            if self.sessions.get(session_id, {}).get("busy"):
                raise FileMemError("Cancel the active run before closing its session.")
            self.sessions.pop(session_id, None)
            if delete:
                with self.store.db:
                    self.store.db.execute(
                        "DELETE FROM recovery_decisions WHERE session_id=?", (session_id,)
                    )
                    self.store.db.execute(
                        "DELETE FROM retained_sessions WHERE id=?", (session_id,)
                    )
                self.result_objects.collect(self.store.db)
            return {"session": session_id, "closed": True, "deleted": delete}
