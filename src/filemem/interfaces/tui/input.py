"""Line editing, completion and bracketed-paste decoding."""

import curses
import time
from dataclasses import dataclass
from filemem.interfaces.text import safe_text


@dataclass
class Editor:
    text: str = ""
    cursor: int = 0
    limit: int = 4000

    def set(self, text: str):
        self.text = safe_text(text)[: self.limit]
        self.cursor = len(self.text)

    def key(self, key):
        if key in (curses.KEY_BACKSPACE, "\x7f", "\b"):
            if self.cursor:
                self.text = self.text[: self.cursor - 1] + self.text[self.cursor :]
                self.cursor -= 1
        elif key == curses.KEY_DC:
            self.text = self.text[: self.cursor] + self.text[self.cursor + 1 :]
        elif key == curses.KEY_LEFT:
            self.cursor = max(0, self.cursor - 1)
        elif key == curses.KEY_RIGHT:
            self.cursor = min(len(self.text), self.cursor + 1)
        elif key in (curses.KEY_HOME, "\x01"):
            self.cursor = 0
        elif key in (curses.KEY_END, "\x05"):
            self.cursor = len(self.text)
        elif key == "\x15":
            self.text, self.cursor = self.text[self.cursor :], 0
        elif key == "\x0f":
            self.insert("\n")
        elif isinstance(key, str) and key.isprintable():
            self.insert(key)

    def insert(self, value: str):
        if len(self.text) + len(value) <= self.limit:
            self.text = self.text[: self.cursor] + value + self.text[self.cursor :]
            self.cursor += len(value)

@dataclass
class Completion:
    id: int
    operation: str
    result: object = None
    error: str | None = None
    event: dict | None = None
    error_code: str | None = None
    permission_request: dict | None = None

class PasteDecoder:
    """Recognize bracketed paste without executing embedded Enter/shortcut keys."""

    def __init__(self):
        self.prefix = ""
        self.content: list[str] | None = None
        self.tail = ""
        self.started = 0.0

    def feed(self, key):
        if self.content is not None:
            if isinstance(key, str):
                self.tail += key
                if self.tail.endswith("\x1b[201~"):
                    content = "".join(self.content) + self.tail[:-6]
                    self.content, self.tail = None, ""
                    return [("paste", content[:4000])]
                if len(self.tail) > 6:
                    if len(self.content) < 4000:
                        self.content.append(self.tail[0])
                    self.tail = self.tail[1:]
            return []
        if self.prefix or key == "\x1b":
            if not self.prefix:
                self.started = time.monotonic()
            if not isinstance(key, str):
                self.prefix = ""
                return [key]
            self.prefix += key
            if self.prefix == "\x1b[200~":
                self.prefix, self.content = "", []
            elif not "\x1b[200~".startswith(self.prefix):
                self.prefix = ""  # Ignore unsupported escape sequences.
            return []
        return [key]

    def expire(self):
        if self.prefix and time.monotonic() - self.started > 0.1:
            self.prefix = ""
            return ["\x1b"]
        return []
