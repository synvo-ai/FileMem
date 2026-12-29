"""Terminal cell width, clipping and wrapping."""

import unicodedata
from filemem.interfaces.text import safe_text


HELP = (
    "Ask: type a question, Enter sends · Ctrl+O new line · Ctrl+X or /cancel stops\n"
    "Files: /add FOLDER · /sources · /index · /catalog\n"
    "Search: /search WORDS (no model needed) · /search-catalog NAME\n"
    "Notes: /remember TEXT · /memory\n"
    "Chat: /new or Ctrl+N · /save keeps it · /sessions · /resume ID · Ctrl+L clears the screen\n"
    "Model: /config · /thinking LEVEL or Ctrl+T · /stream on|off\n"
    "Online: /privacy · /approve queries|memories|#N · /local-only\n"
    "Other: /jobs [ID] · /recovery ID · /reconnect · /exit or Ctrl+Q\n"
    "Keys: F2 sources panel (Up/Down, Space opens) · F3 refresh · PgUp/PgDn or mouse wheel scroll\n"
    "Tab completes commands and the folder after /add · /mouse off lets you select text\n"
    "Esc stops waiting for an answer; FileMem still finishes it\n"
    "Closing this screen keeps FileMem running in the background: filemem stop ends it."
)

COMMANDS = (
    "/add", "/approve", "/cancel", "/catalog", "/config", "/exit", "/help", "/index", "/jobs",
    "/local-only", "/memory", "/mouse", "/new", "/privacy", "/reconnect", "/recovery", "/remember",
    "/resume", "/save", "/search", "/search-catalog", "/sessions", "/sources", "/stream",
    "/thinking",
)

def cell_width(text: str) -> int:
    return sum(
        (
            0
            if unicodedata.combining(c)
            else 2 if unicodedata.east_asian_width(c) in "WF" else 1
        )
        for c in text
    )

def clip(text: str, width: int) -> str:
    result, used = [], 0
    for char in safe_text(text).replace("\t", "    "):
        size = cell_width(char)
        if used + size > max(0, width):
            break
        result.append(char)
        used += size
    return "".join(result)

def wrap(text: str, width: int) -> list[str]:
    """Wrap by terminal cells, preserving explicit newlines and evidence text."""
    width = max(2, width)
    lines, current, used = [], [], 0
    for char in safe_text(text).replace("\t", "    "):
        size = cell_width(char)
        if char == "\n":
            lines.append("".join(current))
            current, used = [], 0
            continue
        if used + size > width:
            lines.append("".join(current))
            current, used = [], 0
        current.append(char)
        used += size
    lines.append("".join(current))
    return lines

def flow(text: str, width: int) -> list[str]:
    """Word-wrap prose; hard-wrap only long tokens such as paths."""
    lines = []
    for paragraph in safe_text(text).replace("\t", "    ").split("\n"):
        current = ""
        for word in paragraph.split():
            candidate = (current + " " + word) if current else word
            if cell_width(candidate) <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                pieces = wrap(word, width)
                lines.extend(pieces[:-1])
                current = pieces[-1]
        lines.append(current)
    return lines
