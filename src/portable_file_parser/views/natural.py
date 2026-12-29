from __future__ import annotations

import html
import json
import re
from typing import Any


def _value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        if "bytes_hex" in value:
            return f"<binary {value.get('size', 0)} bytes>"
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(_value(item) for item in value)
    return str(value)


def _markdown_cell(value: Any) -> str:
    return _value(value).replace("\\", "\\\\").replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>")


def markdown_table(rows: list[list[Any]]) -> str:
    if not rows:
        return ""
    width = max((len(row) for row in rows), default=0)
    if width == 0:
        return ""
    normalized = [list(row) + [None] * (width - len(row)) for row in rows]

    def line(row: list[Any]) -> str:
        return "| " + " | ".join(_markdown_cell(value) for value in row) + " |"

    return "\n".join([line(normalized[0]), line(["---"] * width), *(line(row) for row in normalized[1:])])


def markdown_kv(rows: list[list[Any]], max_columns: int = 7) -> str:
    if len(rows) < 2:
        return ""
    width = max((len(row) for row in rows), default=0)
    if width == 0 or width > max_columns:
        return ""
    normalized = [list(row) + [None] * (width - len(row)) for row in rows]
    headers = [_value(value).strip() for value in normalized[0]]
    if any(not header for header in headers) or len({header.casefold() for header in headers}) != len(headers):
        return ""

    records = []
    for row in normalized[1:]:
        if all(value in (None, "") for value in row):
            continue
        pairs = [f"- **{_markdown_cell(key)}**: {_markdown_cell(value)}" for key, value in zip(headers, row)]
        records.append(f"### Record {len(records) + 1}\n" + "\n".join(pairs))
    return "\n\n".join(records)


def csv_sections(content: dict[str, Any]):
    """Render complete retained records with their original logical row identity."""
    rows = content.get("rows", [])
    if not rows:
        return
    headers = rows[0]
    rectangular = bool(headers) and all(not row or len(row) == len(headers) for row in rows)
    names = [_value(value).strip() for value in headers]
    valid_header = (len(rows) > 1 and 0 < len(headers) < 8 and all(names)
                    and len({name.casefold() for name in names}) == len(names))
    if rectangular and valid_header:
        number = 0
        for row_number, row in enumerate(rows[1:], 2):
            if all(value in (None, "") for value in row):
                continue
            number += 1
            text = markdown_kv([headers, row]).replace("### Record 1\n", f"### Record {number}\n", 1)
            yield f"row:{row_number}", "record", text, {"headers": headers, "row": row, "row_number": row_number}
    else:
        yield "csv:table", "table", markdown_table(rows), {"rows": rows, "header_binding": "unverified"}


def _shape(shape: list[Any]) -> str:
    return " × ".join(str(value) for value in shape) if shape else "unknown"


def _docx_runs(block: dict[str, Any]) -> str:
    output = []
    for run in block.get("runs", []):
        text = html.escape(_value(run.get("text")))
        font = run.get("font", {})
        if font.get("underline"):
            text = f"<u>{text}</u>"
        if font.get("italic"):
            text = f"*{text}*"
        if font.get("bold"):
            text = f"**{text}**"
        output.append(text)
    return "".join(output) or html.escape(_value(block.get("text")))


def _docx_container(payload: dict[str, Any]) -> str:
    values = []
    for block in payload.get("blocks", []):
        if block.get("kind") == "table":
            if block.get("html"):
                values.append(block["html"])
        elif block.get("text"):
            values.append(_docx_runs(block))
    return "\n\n".join(values) or html.escape(_value(payload.get("text")))


def _docx_typography(runs: list[dict[str, Any]]) -> dict[str, Any]:
    fonts = [run.get("font", {}) for run in runs if run.get("text", "").strip()]
    return {
        "font_families": sorted({font["name"] for font in fonts if font.get("name")}),
        "font_sizes_pt": sorted({font["size_pt"] for font in fonts if font.get("size_pt") is not None}),
    }


def _docx_parts(content: dict[str, Any], part: str) -> list[dict[str, Any]]:
    records = []
    for section in content.get("sections", []):
        for variant, payload in section.get(part, {}).items():
            body = _docx_container(payload)
            if body:
                record = {
                    "section": section.get("section"),
                    "variant": variant,
                    "content": body,
                }
                records.append(record)
    return records


def _docx_revision(item: dict[str, Any]) -> dict[str, Any]:
    changes = {}
    for name, change in (item.get("format_delta") or {}).items():
        detail = {}
        if change.get("before") is not None:
            detail["from"] = change["before"]
        if change.get("after") is not None:
            detail["to"] = change["after"]
        if detail:
            changes[name] = detail
    value = {
        "id": item.get("id"),
        "type": item.get("type"),
        "text": item.get("text"),
        "author": item.get("author"),
        "date": item.get("date"),
        "effect": item.get("accepted_view_effect"),
        "format_changes": changes,
    }
    return {key: detail for key, detail in value.items() if detail not in (None, {}, [])}


def _docx_thread(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "thread_id": item.get("thread_id"),
        "selected_text": item.get("commented_text"),
        "comments": [
            {
                key: value for key, value in {
                    "id": comment.get("id"),
                    "author": comment.get("author"),
                    "date": comment.get("date"),
                    "text": comment.get("text"),
                    "reply_to": comment.get("parent_id"),
                    "depth": comment.get("reply_depth"),
                    "done": comment.get("done"),
                }.items() if value is not None
            }
            for comment in item.get("comments", [])
        ],
    }


def _docx(content: dict[str, Any]) -> list[dict[str, Any]]:
    headers = _docx_parts(content, "headers")
    footers = _docx_parts(content, "footers")
    pages = []
    for page in content.get("pages", []):
        page_number = page.get("page")
        revisions = [
            item for item in content.get("tracked_changes", [])
            if item.get("page") == page_number or (item.get("page") is None and page_number == 1)
        ]
        notes = [
            item for item in content.get("footnotes", [])
            if item.get("page") == page_number or (item.get("page") is None and page_number == 1)
        ]
        threads = []
        for item in content.get("comment_threads", []):
            start = item.get("page_start") or item.get("page")
            end = item.get("page_end") or item.get("page")
            if (start is None and page_number == 1) or (start is not None and end is not None and start <= page_number <= end):
                threads.append(item)
        def marked(parts, tag):
            return "\n\n".join(
                f'<{tag} data-section="{item["section"]}" data-variant="{html.escape(str(item["variant"]), quote=True)}">\n{item["content"]}\n</{tag}>'
                for item in parts
            )
        body = "\n\n".join(filter(None, (
            marked(headers, "header"), page.get("markdown", page.get("html", "")), marked(footers, "footer"),
        )))
        pages.append({
            "page": page_number,
            "content": body,
            "typography": _docx_typography(page.get("runs", [])),
            "footnotes": [{"id": item.get("id"), "text": item.get("text")} for item in notes],
            "tracked_changes": [_docx_revision(item) for item in revisions],
            "comment_threads": [_docx_thread(item) for item in threads],
        })
    return pages


def _header(headers: dict[str, Any], name: str) -> str:
    for key, value in headers.items():
        if key.lower() == name.lower():
            return _value(value)
    return ""


def _eml(content: dict[str, Any]) -> str:
    headers = content.get("headers", {})
    lines = []
    for name in ("From", "To", "Cc", "Reply-To", "Date", "Subject"):
        if value := _header(headers, name):
            lines.append(f"{name}: {value}")
    bodies = content.get("bodies", [])
    body = next((item.get("text", "") for item in bodies if item.get("content_type") == "text/plain"), "")
    if not body and bodies:
        body = bodies[0].get("text", "")
    if body:
        lines.extend(["", body])
    return "\n".join(lines)


def _property(properties: dict[str, Any], name: str) -> Any:
    for key, value in properties.items():
        if key.upper() == name or key.upper().startswith(name + ";"):
            return value
    return None


def _ics(content: dict[str, Any]) -> str:
    if "calendars" in content:
        from portable_file_parser.details.calendar_details import calendar_markdown

        return calendar_markdown(content)
    sections = []
    labels = {
        "DTSTART": "Start", "DTEND": "End", "DUE": "Due", "LOCATION": "Location",
        "STATUS": "Status", "ORGANIZER": "Organizer", "ATTENDEE": "Attendees",
    }
    for component in content.get("components", []):
        kind = _value(component.get("type"))
        if kind not in {"VEVENT", "VTODO", "VJOURNAL"}:
            continue
        properties = component.get("properties", {})
        summary = _value(_property(properties, "SUMMARY")) or kind.title()
        lines = [f"## {summary}"]
        for key, label in labels.items():
            if value := _value(_property(properties, key)):
                lines.append(f"- {label}: {value}")
        if description := _value(_property(properties, "DESCRIPTION")):
            lines.extend(["", description])
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _fence(text: str, language: str = "") -> str:
    fence = "````" if "```" in text else "```"
    return f"{fence}{language}\n{text}\n{fence}"


def _output_text(output: dict[str, Any]) -> str:
    if output.get("output_type") == "error":
        title = ": ".join(filter(None, (_value(output.get("ename")), _value(output.get("evalue")))))
        traceback_value = output.get("traceback", [])
        traceback = "\n".join(_value(line) for line in traceback_value) if isinstance(traceback_value, list) else _value(traceback_value)
        return "\n".join(filter(None, (title, traceback)))
    if text := output.get("text"):
        return "".join(text) if isinstance(text, list) else _value(text)
    data = output.get("data", {})
    for mime in ("text/markdown", "text/plain", "text/html"):
        if mime in data:
            value = data[mime]
            return "".join(value) if isinstance(value, list) else _value(value)
    return ""


def _ipynb(content: dict[str, Any]) -> str:
    if "cells" not in content:
        text = content.get("text", "")
        return _fence(text, "json") if text else ""
    metadata = content.get("metadata", {})
    language = _value(metadata.get("language_info", {}).get("name")) or _value(metadata.get("kernelspec", {}).get("language")) or "python"
    rendered = []
    for cell in content.get("cells", []):
        source = cell.get("source", "")
        cell_type = cell.get("cell_type")
        if cell_type == "code":
            rendered.append(_fence(source, language))
        else:
            rendered.append(source)
        outputs = [text for output in cell.get("outputs", []) if (text := _output_text(output))]
        if outputs:
            rendered.append(_fence("\n\n".join(outputs), "text"))
    return "\n\n".join(part for part in rendered if part)


def _image(kind: str, content: dict[str, Any]) -> str:
    label = (content.get("format") or kind).upper()
    size = content.get("size_pixels", [])
    if kind == "gif" or content.get("animated"):
        base = f"Animated GIF, {_shape(size)} pixels, {content.get('frame_count', 0)} frames."
    else:
        base = f"{label} image" + (f", {_shape(size)} pixels." if size else ".")
    details = []
    exif = content.get("exif_named", {})
    camera = " ".join(filter(None, (_value(exif.get("Make")), _value(exif.get("Model"))))).strip()
    if camera:
        details.append(f"Camera: {camera}.")
    captured = _value(exif.get("DateTimeOriginal") or exif.get("DateTime"))
    if captured:
        details.append(f"Captured: {captured}.")
    gps = content.get("gps", {})
    if gps.get("latitude") is not None and gps.get("longitude") is not None:
        details.append(f"Location: {gps['latitude']}, {gps['longitude']}.")
    text_metadata = content.get("text_metadata", {})
    for key in ("Title", "Description", "Comment", "comment"):
        if value := _value(text_metadata.get(key)):
            details.append(f"{key.title()}: {value}")
    return " ".join([base, *details])


def _media(kind: str, content: dict[str, Any]) -> str:
    label = {"mp3": "MP3 audio", "mp4": "MP4 video", "mkv": "MKV video", "wav": "WAV audio"}[kind]
    if not content.get("format") and not content.get("streams"):
        return label + "."
    from portable_file_parser.details.media_details import describe_media
    return describe_media(kind, content)


def _array_values(values: Any, depth: int = 0) -> str:
    if not isinstance(values, list):
        return _value(values)
    if not values:
        return "[]"
    if all(not isinstance(item, list) for item in values):
        return "[" + ", ".join(_value(item) for item in values) + "]"
    indentation = " " * (depth + 1)
    inner = (",\n" + indentation).join(_array_values(item, depth + 1) for item in values)
    return "[" + inner + "]"


def _npy(content: dict[str, Any]) -> str:
    if "shape" not in content or "dtype" not in content:
        return ""
    heading = f"{content['dtype']} array with shape {_shape(content.get('shape', []))}"
    if "values" in content:
        return heading + "\n" + _array_values(content["values"])
    if "sample" in content:
        return heading + "\nSample: " + _array_values(content["sample"]) + " …"
    if content.get("contains_python_objects"):
        return heading + "\nObject values were not loaded."
    return heading


def _npz(content: dict[str, Any]) -> str:
    rows = []
    for item in content.get("arrays", []):
        if "shape" not in item or "dtype" not in item:
            continue
        name = re.sub(r"\.npy$", "", _value(item.get("name")), flags=re.IGNORECASE)
        rows.append(f"- {name} — {_shape(item.get('shape', []))} {item['dtype']} array")
    return "\n".join(rows)


def _pdf(content: dict[str, Any]) -> str:
    pages = []
    for page in content.get("pages", []):
        # Table-heavy pages use row-preserving text so labels stay with their
        # column values; other pages keep PyMuPDF's block order.
        text = (page.get("layout_text") or page.get("text", "")).strip() or "No extractable text."
        pages.append(f"--- Page {page.get('page')} ---\n{text}")
    return "\n\n".join(pages)


def _pptx(content: dict[str, Any]) -> str:
    slides = []
    for slide in content.get("slides", []):
        text_parts = []
        tables = []
        for shape in slide.get("shapes", []):
            paragraphs = shape.get("paragraphs", [])
            for paragraph in paragraphs:
                text = paragraph.get("text", "").strip()
                if not text:
                    continue
                level = int(paragraph.get("level") or 0)
                text_parts.append(("  " * max(0, level) + "- " if level else "") + text)
            if table := shape.get("table"):
                if rendered := markdown_table(table.get("rows", [])):
                    tables.append(rendered)
        title = next((part for part in text_parts if not part.startswith("- ")), "")
        heading = f"## Slide {slide.get('slide')}" + (f": {title}" if title else "")
        if title:
            text_parts.remove(title)
        parts = [heading, *text_parts, *tables]
        if notes := (slide.get("notes") or "").strip():
            parts.extend(["### Speaker notes", notes])
        slides.append("\n\n".join(part for part in parts if part))
    return "\n\n".join(slides)


def _xlsx_cell(cell: dict[str, Any]) -> Any:
    formula = cell.get("formula")
    cached = cell.get("cached_value")
    if formula and cached not in (None, ""):
        return f"{_value(cached)} ({formula})"
    if formula:
        return formula
    return cell.get("value")


def worksheet_text(sheet: dict[str, Any]) -> str:
    """One native worksheet view, with annotations distinct from cell values."""
    from portable_file_parser.details.sheet_regions import sheet_content

    view = sheet_content(sheet)
    parts = [f"## {sheet.get('title', 'Sheet')}"]
    if view.get("content"):
        parts.append(view["content"])
    for sector in view.get("sectors", []):
        parts.append(f"### Range {sector['range']}\n{sector['content']}")
    formulas = [
        cell for row in sheet.get("rows", []) for cell in row
        if cell.get("formula") is not None
    ]
    if formulas:
        lines = ["Formula cells: stored expressions and producer-supplied cached values, not recalculated."]
        for cell in formulas:
            cached = cell.get("cached_value")
            value = "unavailable" if cached is None else json.dumps(cached, ensure_ascii=False)
            lines.append(
                f"- {cell['coordinate']}: formula {json.dumps(cell['formula'], ensure_ascii=False)}; "
                f"cached value: {value}"
            )
        parts.append("\n".join(lines))
    if view.get("comments"):
        lines = ["Cell comments (source annotations, not cell values):"]
        for comment in view["comments"]:
            lines.append(
                f"- {comment['cell']} (author: {_markdown_cell(comment.get('author'))}): "
                + _markdown_cell(comment.get("text"))
            )
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _trim_rows(rows: list[list[Any]]) -> list[list[Any]]:
    rendered = [[_xlsx_cell(cell) for cell in row] for row in rows]
    while rendered and all(value in (None, "") for value in rendered[-1]):
        rendered.pop()
    width = max((len(row) for row in rendered), default=0)
    while width and all((row[index] if index < len(row) else None) in (None, "") for row in rendered for index in [width - 1]):
        width -= 1
    return [row[:width] for row in rendered]


def _sqlite(content: dict[str, Any]) -> str:
    sampling = content.get("sampling", {})
    tables = ["SQLite bounded sample; row order unspecified; total row counts not computed."]
    if sampling.get("schema_truncated"):
        tables.append("Schema truncated by configured object limit; omitted objects were not sampled.")
    for item in content.get("schema", []):
        if item.get("type") != "table" or not item.get("columns"):
            continue
        headers = [column.get("name", "") for column in item.get("columns", [])]
        rows = [headers, *item.get("sample_rows", [])]
        rendered = markdown_table(rows)
        sample = item.get("sampling", {})
        coverage = f"Sample rows returned: {len(item.get('sample_rows', []))}; limit: {sample.get('row_limit', 'unknown')}."
        if sample.get("has_more_rows"):
            coverage += " Sample truncated; additional rows omitted, total unknown."
        tables.append(f"## {item.get('name')}\n\n{coverage}" + (f"\n\n{rendered}" if rendered else ""))
    return "\n\n".join(tables)


def render_content(kind: str, content: dict[str, Any]) -> str | list[dict[str, Any]]:
    if content.get("error"):
        return ""
    if content.get("inspection") == "metadata_only" and kind != "bin":
        return ""
    if kind == "bin":
        return "Opaque binary; payload was not interpreted."
    if kind in {"txt", "log", "md", "py"}:
        return content.get("text", "")
    if kind == "csv":
        return "\n\n".join(section[2] for section in csv_sections(content))
    if kind == "json":
        if "value" in content:
            return json.dumps(content["value"], ensure_ascii=False, indent=2)
        return content.get("text", "")
    if kind == "docx":
        return _docx(content)
    if kind == "eml":
        return _eml(content)
    if kind == "ics":
        return _ics(content)
    if kind == "ipynb":
        return _ipynb(content)
    if kind in {"gif", "jpeg", "jpg", "png"}:
        return _image(kind, content) if content else ""
    if kind in {"mp3", "mp4", "mkv", "wav"}:
        return _media(kind, content)
    if kind == "npy":
        return _npy(content)
    if kind == "npz":
        return _npz(content)
    if kind == "pdf":
        from portable_file_parser.details.pdf_details import page_content
        return [page_content(page) for page in content.get("pages", [])]
    if kind in {"pkl", "pt", "pth"}:
        return ""
    if kind == "pptx":
        slides = []
        for slide in content.get("slides", []):
            body = _pptx({"slides": [{**slide, "notes": None}]})
            slides.append({"slide": slide["slide"], "content": body, "typography": slide.get("typography", {"font_families": [], "font_sizes_pt": []}), "transitions": slide.get("transitions", []), "effects": slide.get("effects", []), "notes": slide.get("notes") or "", "comments": slide.get("comments", []), "images": [{**shape["image"], "bbox_emu": shape["bbox_emu"]} for shape in slide.get("shapes", []) if shape.get("image")]})
        return slides
    if kind == "sqlite":
        return _sqlite(content)
    if kind == "xlsx":
        from portable_file_parser.details.sheet_regions import sheet_content
        return [sheet_content(sheet) for sheet in content.get("sheets", [])]
    return ""
