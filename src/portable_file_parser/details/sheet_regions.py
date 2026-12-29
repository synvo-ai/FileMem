"""Coordinate-based worksheet regions, not a reconstruction of Excel's visual layout."""
import html


def sectors(sheet):
    from openpyxl.utils.cell import range_boundaries, get_column_letter
    from portable_file_parser.views.natural import _xlsx_cell
    cells = {}
    occupied = set()
    for row_index, row in enumerate(sheet.get("rows", []), 1):
        for column, cell in enumerate(row, 1):
            cells[(row_index, column)] = cell
            if cell.get("value") is not None or cell.get("comment"):
                occupied.add((row_index, column))
    merges = []
    for ref in sheet.get("merged_ranges", []):
        left, top, right, bottom = range_boundaries(ref)
        if (top, left) in occupied:
            merges.append((top, left, bottom, right))
            # Only extend inside the bounded cells actually inspected.
            occupied.update((r, c) for r in range(top, min(bottom, len(sheet["rows"])) + 1)
                            for c in range(left, min(right, len(sheet["rows"][r - 1])) + 1))
    groups = []
    for start in sorted(occupied):
        if start not in occupied:
            continue
        occupied.remove(start)
        group, pending = [start], [start]
        while pending:
            r, c = pending.pop()
            for neighbor in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if neighbor in occupied:
                    occupied.remove(neighbor)
                    group.append(neighbor)
                    pending.append(neighbor)
        groups.append(group)
    result = []
    for index, group in enumerate(groups, 1):
        members = set(group)
        top, bottom = min(r for r, c in group), max(r for r, c in group)
        left, right = min(c for r, c in group), max(c for r, c in group)
        bounds = f"{get_column_letter(left)}{top}:{get_column_letter(right)}{bottom}"
        rows = []
        for r in range(top, bottom + 1):
            rendered = []
            for c in range(left, right + 1):
                merge = next((item for item in merges if item[0] <= r <= item[2] and item[1] <= c <= item[3]), None)
                if merge and (r, c) != merge[:2]:
                    continue
                attrs = f' rowspan="{min(merge[2], bottom) - r + 1}" colspan="{min(merge[3], right) - c + 1}"' if merge else ""
                value = _xlsx_cell(cells.get((r, c), {})) if (r, c) in members else ""
                rendered.append(f"<td{attrs}>{html.escape('' if value is None else str(value)).replace(chr(10), '<br>')}</td>")
            rows.append("<tr>" + "".join(rendered) + "</tr>")
        result.append({"sector": index, "range": bounds, "content": "<table>" + "".join(rows) + "</table>", "method": "occupied_cell_connectivity"})
    return result


def sheet_content(sheet):
    from portable_file_parser.views.natural import _trim_rows, markdown_kv
    rows = _trim_rows(sheet.get("rows", []))
    complex_layout = any(sheet.get(key) for key in ("merged_ranges", "tables", "images", "chart_count"))
    kv = "" if complex_layout else markdown_kv(rows)
    regions = sectors(sheet)
    # Multiple disjoint areas must not be collapsed into a fictitious record table.
    if len(regions) != 1:
        kv = ""
    result = {"sheet": sheet["title"], "content": kv, "sectors": [] if kv else regions}
    comments = [dict(cell=cell["coordinate"], **cell["comment"]) for row in sheet.get("rows", []) for cell in row if cell.get("comment")]
    if comments:
        result["comments"] = comments
    for key in ("images", "charts"):
        if sheet.get(key):
            result[key] = sheet[key]
    return result
