"""A small Markdown subset for answers in the terminal.

Answers are untrusted text, so this only changes layout: headings, lists,
quotes, code blocks and pipe tables. Styles come from the line's role, never
from markup the text could use to imitate FileMem's own notices.
"""

import re

from filemem.interfaces.tui.text import cell_width, clip, flow, wrap

_INLINE = (
    (re.compile(r"\*\*(.+?)\*\*|__(.+?)__"), lambda m: m.group(1) or m.group(2)),
    (re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)"), lambda m: m.group(1)),
    (re.compile(r"`([^`\n]+)`"), lambda m: m.group(1)),
    (re.compile(r"!?\[([^\]\n]+)\]\(([^)\s]+)\)"),
     lambda m: m.group(1) if m.group(1) == m.group(2) else f"{m.group(1)} ({m.group(2)})"),
)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBER = re.compile(r"^(\s*)(\d{1,3})[.)]\s+(.*)$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def inline(text: str) -> str:
    """Drop emphasis markers; keep citation labels such as [3] unchanged."""
    for pattern, replace in _INLINE:
        text = pattern.sub(replace, text)
    return text


def _cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [inline(cell.strip()) for cell in line.split("|")]


def _table(rows: list[list[str]], width: int) -> list[tuple[str, str]]:
    columns = max(len(row) for row in rows)
    rows = [row + [""] * (columns - len(row)) for row in rows]
    sizes = [max(cell_width(row[i]) for row in rows) for i in range(columns)]
    if sum(sizes) + 3 * (columns - 1) > width:
        # Too wide for the panel: one "header: value" line per cell instead.
        lines = []
        header, *body = rows
        for row in body or [header]:
            for name, value in zip(header, row):
                lines.extend((line, "normal") for line in flow(f"{name}: {value}", width))
            lines.append(("", "normal"))
        return lines

    def render(row):
        return clip(" │ ".join(cell + " " * (size - cell_width(cell))
                               for cell, size in zip(row, sizes)).rstrip(), width)

    rule = "─┼─".join("─" * size for size in sizes)
    lines = [(render(rows[0]), "accent"), (clip(rule, width), "border")]
    lines.extend((render(row), "normal") for row in rows[1:])
    return lines


def rows(text: str, width: int) -> list[tuple[str, str]]:
    """Return (line, style) pairs for one answer."""
    width = max(8, width)
    lines: list[tuple[str, str]] = []
    source = text.replace("\r\n", "\n").split("\n")
    index = 0
    while index < len(source):
        line = source[index]
        if line.strip().startswith("```"):
            index += 1
            while index < len(source) and not source[index].strip().startswith("```"):
                lines.extend(("  " + piece, "muted") for piece in wrap(source[index], width - 2))
                index += 1
            index += 1
            continue
        if ("|" in line and index + 1 < len(source)
                and _TABLE_SEPARATOR.match(source[index + 1]) and "|" in source[index + 1]):
            table = [_cells(line)]
            index += 2
            while index < len(source) and "|" in source[index] and source[index].strip():
                table.append(_cells(source[index]))
                index += 1
            lines.extend(_table(table, width))
            continue
        index += 1
        if heading := _HEADING.match(line):
            lines.extend((piece, "accent") for piece in flow(inline(heading.group(2)), width))
        elif _RULE.match(line):
            lines.append(("─" * min(width, 40), "border"))
        elif line.lstrip().startswith(">"):
            body = inline(line.lstrip()[1:].lstrip())
            lines.extend(("│ " + piece, "muted") for piece in flow(body, width - 2))
        elif item := _BULLET.match(line):
            indent = min(len(item.group(1)) // 2, 4) * 2
            pieces = flow(inline(item.group(2)), width - indent - 2)
            lines.append((" " * indent + "• " + pieces[0], "normal"))
            lines.extend((" " * (indent + 2) + piece, "normal") for piece in pieces[1:])
        elif item := _NUMBER.match(line):
            indent = min(len(item.group(1)) // 2, 4) * 2
            marker = item.group(2) + ". "
            pieces = flow(inline(item.group(3)), width - indent - len(marker))
            lines.append((" " * indent + marker + pieces[0], "normal"))
            lines.extend((" " * (indent + len(marker)) + piece, "normal") for piece in pieces[1:])
        else:
            lines.extend((piece, "normal") for piece in flow(inline(line), width))
    return lines
