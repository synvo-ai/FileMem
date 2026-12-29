"""Row-preserving text for table-heavy PDF pages.

PyMuPDF's default ``get_text("text")`` emits table cells as separate blocks,
so a row label and its column values end up on different lines in arbitrary
order and a reader cannot tell which number belongs to which column. For pages
that look like numeric tables, rebuild visual rows from word geometry: words
sharing a baseline band are joined left to right and wide gaps become `` | ``
cell separators. Prose pages (including multi-column layouts, where joining by
row would interleave columns) keep the default text.
"""
from __future__ import annotations

import re
from typing import Any

_NUMERIC = re.compile(r"^[\s$€£¥(+\-–—]*[\d.,]+%?\)?[\s%]*$|^[-–—]$")
_PROSE = re.compile(r"[A-Za-z]{3,}(?:\s+[A-Za-z,;:'’()-]+){4,}")

# Tunables: a page is table-like when enough rows carry several numeric cells.
_ROW_TOLERANCE = 2.5
_GAP_FACTOR = 1.2
_MIN_TABLE_ROWS = 5
_MIN_NUMERIC_CELLS = 2
_MAX_PROSE_SPLIT_ROWS = 4


def _rows(words: list[Any]) -> list[list[list[Any]]]:
    rows: list[tuple[float, list[Any]]] = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        center = (word[1] + word[3]) / 2
        if rows and abs(rows[-1][0] - center) <= _ROW_TOLERANCE:
            rows[-1][1].append(word)
        else:
            rows.append((center, [word]))
    cells_by_row = []
    for _, row in rows:
        row.sort(key=lambda w: w[0])
        cells: list[list[Any]] = []
        previous = None
        for word in row:
            height = max(1.0, (previous[3] - previous[1]) if previous else 1.0)
            if previous is None or word[0] - previous[2] > height * _GAP_FACTOR:
                cells.append([word])
            else:
                cells[-1].append(word)
            previous = word
        cells_by_row.append(cells)
    return cells_by_row


def _cell_text(cell: list[Any]) -> str:
    return " ".join(word[4] for word in cell)


def layout_text(page: Any) -> str | None:
    """Return row-preserving text for a numeric-table page, else ``None``."""
    try:
        words = page.get_text("words")
    except Exception:
        return None
    if not words:
        return None
    rows = [[_cell_text(cell) for cell in row] for row in _rows(words)]
    table_rows = sum(
        1 for cells in rows
        if len(cells) >= 2
        and sum(bool(_NUMERIC.match(cell)) for cell in cells) >= _MIN_NUMERIC_CELLS
    )
    prose_splits = sum(
        1 for cells in rows
        if len(cells) >= 2 and sum(bool(_PROSE.search(cell)) for cell in cells) >= 2
    )
    if table_rows < _MIN_TABLE_ROWS or prose_splits > _MAX_PROSE_SPLIT_ROWS:
        return None
    return "\n".join(" | ".join(cells) for cells in rows)
