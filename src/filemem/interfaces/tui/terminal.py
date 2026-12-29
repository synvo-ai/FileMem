"""Curses rendering, key handling and the TUI entry point."""

import curses
import sys
import time
from pathlib import Path
from filemem.errors import FileMemError
from filemem.interfaces.client import OwnerClient
from filemem.interfaces.text import safe_text
from filemem.interfaces.tui.controller import Controller
from filemem.interfaces.tui.input import PasteDecoder
from filemem.interfaces.tui.state import Layout, Palette
from filemem.interfaces.tui.text import COMMANDS, cell_width, clip, wrap


# ncurses 6 reports the wheel as buttons 4 and 5; builds without button 5
# report "wheel down" as bit 0x200000.
_WHEEL_DOWN = getattr(curses, "BUTTON5_PRESSED", 0) or 0x200000


class Terminal:
    def __init__(self, screen, controller: Controller):
        self.screen = screen
        self.controller = controller
        self.style = Palette()
        self.chat_scroll = 0
        self.evidence_scroll = 0
        self.evidence_focus = False
        self.evidence_selected = 0
        self.modal_scroll = 0
        self.modal_cursor = None

    def put(self, row, column, text, width, attribute=0):
        rows, columns = self.screen.getmaxyx()
        if 0 <= row < rows and 0 <= column < columns:
            try:
                self.screen.addstr(
                    row, column, clip(text, min(width, columns - column)), attribute
                )
            except curses.error:
                pass  # Writing the bottom-right cell may raise after drawing it.

    def heading(self, column, text, width, focused):
        """Draw a section title on row 3, followed by a rule to its full width."""
        text = clip(f" {text} " if focused else text + " ", width)
        used = cell_width(text)
        self.put(3, column, text, width, self.style("focus" if focused else "accent"))
        self.put(3, column + used, "─" * (width - used), width - used, self.style("border"))

    def draw(self):
        screen, app = self.screen, self.controller
        rows, columns = screen.getmaxyx()
        screen.erase()
        self.modal_cursor = None
        if rows < 16 or columns < 50:
            self.put(
                0,
                0,
                "FileMem: enlarge terminal to at least 50×16. Ctrl+Q exits.",
                columns,
            )
            screen.refresh()
            return
        layout = Layout.measure(rows, columns)
        status = app.state.snapshot.get("status", {})
        privacy = app.state.snapshot.get("privacy", {})
        self.put(0, 1, " ◆ FILEMEM ", columns - 2, self.style("brand"))
        if status:
            model = status.get("model") or "no model, search only"
            folders, files = status.get("sources", 0), status.get("indexed_documents", 0)
            summary = (f"{model}  ·  {folders} folder{'s' if folders != 1 else ''}"
                       f"  ·  {files} file{'s' if files != 1 else ''}")
        else:
            summary = "connecting…"
        self.put(0, 14, summary, columns - 15, self.style("accent"))
        local = privacy.get("local_connection")
        if local is None:
            mode = ""
        elif local:
            mode = "Model on this computer"
        elif privacy.get("endpoint") and privacy.get("approvals", {}).get(
                "approval.queries") == privacy.get("endpoint"):
            mode = "Online model · questions allowed"
        else:
            mode = "Online model · nothing is sent until you allow it: /privacy"
        chat = "chat saved" if app.state.snapshot.get("session_retained") else "chat not saved: /save"
        self.put(1, 1, "  ·  ".join(part for part in (mode, chat) if part), columns - 2,
                 self.style("warning" if local is False else "muted"))
        effort = app.state.snapshot.get("config", {}).get("models.answering.reasoning_effort")
        if effort:
            self.put(2, 1, f"Thinking: {effort} · Ctrl+T changes it", columns - 2, self.style("muted"))
        if app.form:
            self.draw_form(layout)
        elif app.confirmation:
            subject, endpoint = app.confirmation
            source_name = app.confirmation_source or next(
                (
                    s.get("root", "")
                    for s in privacy.get("sources", [])
                    if s["id"] == subject
                ),
                "",
            )
            what = {"queries": "your questions", "memories": "your notes"}.get(
                subject, f"text from {source_name or subject}")
            text = (f"SEND DATA TO AN ONLINE MODEL?\n\nWhat: {what}\nTo: {endpoint}\n\n"
                    "The service may keep what it receives. This allows nothing else.\n\n"
                    "Y allows it · N or Esc cancels")
            lines = wrap(text, columns - 4)
            self.modal_scroll = min(
                self.modal_scroll, max(0, len(lines) - layout.body_height)
            )
            for i, line in enumerate(
                lines[self.modal_scroll : self.modal_scroll + layout.body_height]
            ):
                self.put(
                    layout.body_top + i, 2, line, columns - 4, self.style("warning")
                )
        else:
            self.draw_body(layout)
        elapsed = (
            f" · total {app.clock() - app.active[2]:.1f}s"
            if app.active
            else (
                f" · last {app.state.last_seconds:.2f}s"
                if app.state.last_seconds is not None
                else ""
            )
        )
        state = (
            "Not waiting; FileMem finishes in the background"
            if app.detached and app.active
            else app.state.status
        )
        typed = app.editor.text
        idle = not app.form and not app.confirmation and not app.active
        if idle and app.hint:
            state, elapsed = app.hint, ""
        elif idle and typed.startswith("/") and " " not in typed:
            matches = [name for name in COMMANDS if name.startswith(typed)]
            state, elapsed = ("  ".join(matches) + "  · Tab completes" if matches
                              else "unknown command: /help"), ""
        elif idle and typed.startswith("/add ") and len(typed) <= 6:
            state, elapsed = "Folder to add, e.g. ~/Documents · Tab completes the path", ""
        self.put(
            rows - 6,
            1,
            (
                "Y approve · N/Esc cancel · PgUp/PgDn review"
                if app.confirmation
                else (
                    "Tab next field · Ctrl+S save · Esc cancel"
                    if app.form
                    else state + elapsed
                )
            ),
            columns - 2,
            self.style(
                "warning"
                if app.confirmation or app.active
                else (
                    "error"
                    if state == "Request failed"
                    else "success" if state == "Ready" else "accent"
                )
            ),
        )
        hint = clip(" Message · Enter sends · Ctrl+O newline ", columns - 4)
        self.put(
            rows - 5,
            0,
            "╭" + "─" * (columns - 2) + "╮",
            columns,
            self.style("border"),
        )
        self.put(rows - 5, 2, hint, columns - 4, self.style("accent"))
        for row in range(rows - 4, rows - 1):
            self.put(row, 0, "│", 1, self.style("border"))
            self.put(row, columns - 1, "│", 1, self.style("border"))
        lines = wrap(app.editor.text, columns - 4)
        prefix = wrap(app.editor.text[: app.editor.cursor], columns - 4)
        cursor_row, cursor_column = len(prefix) - 1, cell_width(prefix[-1])
        if cursor_column >= columns - 4:
            cursor_row, cursor_column = cursor_row + 1, 0
            if len(lines) <= cursor_row:
                lines.append("")
        visible = 3
        offset = max(0, cursor_row - (visible - 1))
        for i, line in enumerate(lines[offset : offset + visible]):
            self.put(rows - 4 + i, 2, line, columns - 4)
        footer = clip(
            " F2 sources · Ctrl+N new chat · /help · Ctrl+Q quit ", columns - 4
        )
        self.put(
            rows - 1,
            0,
            "╰" + "─" * (columns - 2) + "╯",
            columns,
            self.style("border"),
        )
        self.put(rows - 1, 2, footer, columns - 4, self.style("muted"))
        if not app.form and not app.confirmation:
            screen.move(rows - 4 + cursor_row - offset, 2 + cursor_column)
        elif self.modal_cursor:
            screen.move(*self.modal_cursor)
        screen.refresh()

    def draw_form(self, layout):
        app = self.controller
        lines = [
            "MODEL  ·  Tab next field · Ctrl+S save · Esc cancel",
            "To type an API key, run filemem key in a terminal.",
        ]
        cursor_line, cursor_column = 0, 0
        for i, title in enumerate(
            ("Server address", "Model name", "API key variable (optional; its name, not the key)")
        ):
            editor = app.form[i]
            visible = editor.text
            if i == app.form_focus:
                offset = max(0, editor.cursor - (layout.columns - 8) // 2)
                visible = editor.text[offset:]
                cursor_line = len(lines) + 2
                cursor_column = 3 + cell_width(editor.text[offset : editor.cursor])
            lines += [
                "",
                ("> " if i == app.form_focus else "  ") + title,
                "  " + visible,
            ]
        lines += [
            "",
            "A new address cancels what you allowed to send to the old one.",
            "A key variable is read when FileMem starts: run filemem restart after setting it.",
        ]
        start = max(0, cursor_line - layout.body_height + 2)
        for i, line in enumerate(lines[start : start + layout.body_height]):
            self.put(
                layout.body_top + i,
                1,
                line,
                layout.columns - 2,
                self.style("focus") if line.startswith(">") else 0,
            )
        self.modal_cursor = (
            layout.body_top + cursor_line - start,
            min(cursor_column, layout.columns - 2),
        )

    def draw_body(self, layout):
        app = self.controller
        show_evidence_only = self.evidence_focus and not layout.sidebar
        chat_width = layout.chat_width - 3
        if app.state.evidence:
            self.evidence_selected = min(
                self.evidence_selected, len(app.state.evidence) - 1
            )
        else:
            self.evidence_selected = 0
        selected = self.evidence_selected if self.evidence_focus else None
        lines = (
            app.evidence_rows(chat_width, selected)
            if show_evidence_only
            else app.chat_rows(chat_width, right_align_users=bool(layout.sidebar))
        )
        height = layout.body_height
        self.heading(
            1,
            "SOURCES · Space opens" if show_evidence_only else "CHAT",
            chat_width,
            show_evidence_only,
        )
        if show_evidence_only:
            self.evidence_scroll = min(
                self.evidence_scroll, max(0, len(lines) - height)
            )
            start = self.evidence_scroll
        else:
            self.chat_scroll = min(self.chat_scroll, max(0, len(lines) - height))
            start = max(0, len(lines) - height - self.chat_scroll)
        for row, (line, style) in enumerate(lines[start : start + height]):
            self.put(layout.body_top + row, 1, line, chat_width, self.style(style))
        if layout.sidebar:
            x = layout.chat_width
            self.heading(
                x + 2,
                "SOURCES"
                + (
                    " · draft"
                    if app.state.draft
                    else " · Up/Down · Space opens"
                    if self.evidence_focus
                    else " · F2"
                ),
                layout.sidebar - 3,
                self.evidence_focus,
            )
            for row in range(3, layout.body_top + height):
                self.put(row, x, "│", 1, self.style("border"))
            evidence = app.evidence_rows(layout.sidebar - 3, selected)
            self.evidence_scroll = min(
                self.evidence_scroll, max(0, len(evidence) - height)
            )
            for row, (line, style) in enumerate(
                evidence[self.evidence_scroll : self.evidence_scroll + height]
            ):
                self.put(
                    layout.body_top + row,
                    x + 2,
                    line,
                    layout.sidebar - 3,
                    self.style(style),
                )

    def scroll(self, lines, column):
        """Scroll the panel under the mouse pointer by LINES (negative is up)."""
        rows, columns = self.screen.getmaxyx()
        layout = Layout.measure(rows, columns)
        if self.evidence_focus or (layout.sidebar and column >= layout.chat_width):
            self.evidence_scroll = max(0, self.evidence_scroll + lines)
        else:
            self.chat_scroll = max(0, self.chat_scroll - lines)

    def mouse(self):
        try:
            _, column, _, _, state = curses.getmouse()
        except curses.error:
            return
        if state & curses.BUTTON4_PRESSED:
            self.scroll(-3, column)
        elif state & _WHEEL_DOWN:
            self.scroll(3, column)

    def key(self, key):
        app = self.controller
        if key != "\t":
            app.hint = ""
        if key == curses.KEY_MOUSE:
            if not app.form and not app.confirmation:
                self.mouse()
        elif key in ("\x11",):
            app.exit_requested = True
        elif app.confirmation:
            if key in (curses.KEY_PPAGE, curses.KEY_NPAGE):
                self.modal_scroll = max(
                    0, self.modal_scroll + (5 if key == curses.KEY_NPAGE else -5)
                )
            elif key in ("y", "Y"):
                subject, endpoint = app.confirmation
                app.confirmation = None
                self.modal_scroll = 0
                app.post_refresh = True
                app.schedule("privacy", approve=subject, expected_destination=endpoint)
            elif key in ("n", "N", "\x1b"):
                app.confirmation = None
                self.modal_scroll = 0
                app.message("Privacy", "Approval cancelled.")
        elif app.form:
            if key == "\x1b":
                app.form = None
            elif key in ("\t", curses.KEY_DOWN):
                app.form_focus = (app.form_focus + 1) % 3
            elif key in (curses.KEY_BTAB, curses.KEY_UP):
                app.form_focus = (app.form_focus - 1) % 3
            elif key == "\x13":
                values = {
                    "models.answering." + name: editor.text.strip()
                    for name, editor in zip(
                        ("base_url", "model", "api_key_env"), app.form
                    )
                }
                app.form = None
                app.post_refresh = True
                app.schedule("configure", values=values)
            else:
                app.form[app.form_focus].key(key)
        elif key == curses.KEY_F2:
            self.evidence_focus = not self.evidence_focus
        elif key == "\x14":
            app.change_thinking()
        elif key == "\x18":
            app.cancel()
        elif key == curses.KEY_F3:
            app.schedule("snapshot")
        elif key == "\x0e":
            app.new_chat()
            app.state.evidence_expanded.clear()
            self.chat_scroll = self.evidence_scroll = self.evidence_selected = 0
        elif key == "\x0c":
            app.state.messages.clear()
            app.state.evidence.clear()
            app.state.evidence_expanded.clear()
            app.state.draft = ""
            app.state.revision += 1
            self.chat_scroll = self.evidence_scroll = self.evidence_selected = 0
        elif key in ("\x1b", "\x03"):
            app.detach()
        elif key in (curses.KEY_PPAGE, curses.KEY_NPAGE):
            step = max(1, self.screen.getmaxyx()[0] - 12)
            if self.evidence_focus:
                self.evidence_scroll = max(
                    0,
                    self.evidence_scroll + (step if key == curses.KEY_NPAGE else -step),
                )
            else:
                self.chat_scroll = max(
                    0, self.chat_scroll + (step if key == curses.KEY_PPAGE else -step)
                )
        elif (
            self.evidence_focus
            and app.state.evidence
            and key in (curses.KEY_UP, curses.KEY_DOWN)
        ):
            step = -1 if key == curses.KEY_UP else 1
            self.evidence_selected = max(
                0,
                min(len(app.state.evidence) - 1, self.evidence_selected + step),
            )
        elif self.evidence_focus and app.state.evidence and key == " ":
            app.toggle_evidence(self.evidence_selected)
        elif key == "\t":
            app.complete()
        elif key in ("\n", "\r", curses.KEY_ENTER):
            app.submit()
            self.chat_scroll = self.evidence_scroll = self.evidence_selected = 0
        else:
            app.editor.key(key)

    def loop(self):
        self.screen.keypad(True)
        self.screen.timeout(50)
        try:
            curses.curs_set(1)
            curses.set_escdelay(25)
            curses.raw()  # Ctrl+S must save settings, not trigger terminal flow control.
        except curses.error:
            pass
        dirty, last_clock = True, -1
        paste = PasteDecoder()
        mouse = None
        while not self.controller.exit_requested:
            if self.controller.mouse != mouse:
                mouse = self.controller.mouse
                try:
                    curses.mousemask(curses.BUTTON4_PRESSED | _WHEEL_DOWN if mouse else 0)
                    curses.mouseinterval(0)
                except curses.error:
                    pass
            dirty = self.controller.poll() or dirty
            tick = int(time.monotonic() * 4)
            if self.controller.active and tick != last_clock:
                dirty, last_clock = True, tick
            if dirty:
                self.draw()
                dirty = False
            try:
                key = self.screen.get_wch()
            except curses.error:
                for key in paste.expire():
                    self.key(key)
                    dirty = True
                continue
            if key != curses.KEY_RESIZE:
                for event in paste.feed(key):
                    if isinstance(event, tuple):
                        target = (
                            self.controller.form[self.controller.form_focus]
                            if self.controller.form
                            else self.controller.editor
                        )
                        # Pasting cannot confirm a permission dialog or submit a command.
                        if not self.controller.confirmation:
                            value = safe_text(event[1])
                            if self.controller.form:
                                value = value.replace("\n", " ").replace("\r", " ")
                            target.insert(
                                value[: max(0, target.limit - len(target.text))]
                            )
                    else:
                        self.key(event)
            dirty = True

def run_tui(root: Path, client=None):
    controller = Controller(client or OwnerClient(root))
    try:
        sys.stdout.write("\x1b[?2004h")
        sys.stdout.flush()
        try:
            curses.wrapper(lambda screen: Terminal(screen, controller).loop())
        except curses.error as exc:
            raise FileMemError(
                "Cannot initialize the terminal. Check TERM/terminal support, or use filemem ask."
            ) from exc
    finally:
        sys.stdout.write("\x1b[?2004l")
        sys.stdout.flush()
        controller.close()
