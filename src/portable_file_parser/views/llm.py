from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from portable_file_parser.models import Limits
from portable_file_parser.details.calendar_details import calendar_markdown
from portable_file_parser.utils import json_safe
from portable_file_parser.views.natural import csv_sections, worksheet_text


def _json(value: Any) -> str:
    return json.dumps(json_safe(value), ensure_ascii=False, indent=2)


def _rows(rows: list[Any]) -> str:
    rendered = []
    for row in rows:
        values = row if isinstance(row, list) else [row]
        rendered.append("\t".join("" if value is None else str(value) for value in values))
    return "\n".join(rendered)


@dataclass
class _Builder:
    summary: str
    limits: Limits
    sections: list[dict[str, Any]] = field(default_factory=list)
    used_chars: int = 0
    truncated: bool = False

    def add(self, locator: str, kind: str, value: Any, **metadata: Any) -> None:
        if len(self.sections) >= self.limits.max_llm_sections or self.used_chars >= self.limits.max_llm_chars:
            self.truncated = True
            return
        text = value if isinstance(value, str) else _json(value)
        text = text.replace("\x00", "").strip()
        if not text:
            return
        section_limit = min(self.limits.max_llm_section_chars, self.limits.max_llm_chars - self.used_chars)
        if len(text) > section_limit:
            text = text[:section_limit].rstrip() + "\n[truncated]"
            self.truncated = True
        item = {"locator": locator, "kind": kind, "text": text}
        if metadata:
            item["metadata"] = json_safe(metadata)
        self.sections.append(item)
        self.used_chars += len(text)

    def finish(self) -> dict[str, Any]:
        parts = [self.summary]
        parts.extend(f"[{item['locator']} | {item['kind']}]\n{item['text']}" for item in self.sections)
        return {
            "version": "portable-llm-view/1",
            "summary": self.summary,
            "sections": self.sections,
            "text": "\n\n".join(parts),
            "truncated": self.truncated,
        }


def _office_text(shape: dict[str, Any]) -> str:
    lines = [paragraph.get("text", "") for paragraph in shape.get("paragraphs", [])]
    if table := shape.get("table"):
        lines.append(_rows(table.get("rows", [])))
    return "\n".join(value for value in lines if value)


def docx_typography_text(typography: dict[str, Any]) -> str:
    return (
        "Native DOCX typography (bounded OOXML runs, not rendered fonts):\n"
        + "Font families: " + ", ".join(typography.get("font_families", []))
        + "\nFont sizes (pt): " + ", ".join(str(size) for size in typography.get("font_sizes_pt", []))
        + f"\nUnknown font runs: {typography.get('unknown_font_runs', 0)}"
        + f"; unknown size runs: {typography.get('unknown_size_runs', 0)}"
        + (f"\nRuns omitted by limits: {typography['coverage'].get('runs_omitted', 0)}"
           if isinstance(typography.get("coverage"), dict) and typography["coverage"].get("truncated") else "")
    )


def presentation_summary(slides: list[Any], declared_slide_count: Any) -> dict[str, Any] | None:
    """Render declared slide properties, not inferred visual appearance."""
    font_slides: dict[str, int] = {}
    bold_counts = {"bold": 0, "regular": 0, "unknown": 0}
    title_bold_counts = {"bold": 0, "regular": 0, "unknown": 0}
    transitions: dict[str, list[int]] = {}
    has_properties = False
    for index, slide in enumerate(slides, start=1):
        if not isinstance(slide, dict):
            continue
        number = slide.get("slide")
        if type(number) is not int or number <= 0:
            number = index
        typography = slide.get("typography")
        families = typography.get("font_families") if isinstance(typography, dict) else None
        if isinstance(families, list):
            has_properties = True
            for family in {item.strip() for item in families if isinstance(item, str) and item.strip()}:
                font_slides[family] = font_slides.get(family, 0) + 1
        for key, aggregate in (("bold_counts", bold_counts), ("title_bold_counts", title_bold_counts)):
            counts = slide.get(key)
            if isinstance(counts, dict):
                has_properties = True
                for state in aggregate:
                    value = counts.get(state)
                    if type(value) is int and value >= 0:
                        aggregate[state] += value
        effects = slide.get("transitions")
        if isinstance(effects, list):
            has_properties = True
            for effect in {item.strip() for item in effects if isinstance(item, str) and item.strip()}:
                transitions.setdefault(effect, []).append(number)
    if not has_properties:
        return None
    count = declared_slide_count if type(declared_slide_count) is int and declared_slide_count >= 0 else len(slides)
    lines = ["Native PowerPoint properties extracted from slide OOXML; these describe declared file data, not rendered appearance.",
             f"Slide count: {count}."]
    if font_slides:
        lines.append("Observed font families by slide: " + "; ".join(
            f"{font} ({n} slides)" for font, n in sorted(font_slides.items(), key=lambda item: item[0].casefold())) + ".")
    if any(bold_counts.values()):
        lines.append("Explicit text-run emphasis counts (bold/regular/unknown): "
                     f"{bold_counts['bold']}/{bold_counts['regular']}/{bold_counts['unknown']}.")
    if any(title_bold_counts.values()):
        lines.append("Title-placeholder emphasis counts (bold/regular/unknown): "
                     f"{title_bold_counts['bold']}/{title_bold_counts['regular']}/{title_bold_counts['unknown']}.")
    if transitions:
        lines.append("Declared slide transitions: " + "; ".join(
            f"{effect} on slides {', '.join(str(n) for n in sorted(numbers))}"
            for effect, numbers in sorted(transitions.items())) + ".")
    return {"text": "\n".join(lines), "fields": {
        "kind": "presentation_summary", "slide_count": count,
        "font_family_slide_counts": dict(sorted(font_slides.items())),
        "bold_counts": bold_counts, "title_bold_counts": title_bold_counts,
        "transitions_by_slide": {effect: sorted(numbers) for effect, numbers in sorted(transitions.items())},
        "extractor": "portable.pptx",
    }}


def build_llm_view(kind: str, content: dict[str, Any], limits: Limits) -> dict[str, Any]:
    if error := content.get("error"):
        builder = _Builder(f"{kind.upper()} parser failed without an unsafe fallback.", limits)
        builder.add("parser:error", "error", error)
    elif kind in {"txt", "log", "md", "py"}:
        builder = _Builder(f"{kind.upper()} text with {content.get('line_count', 0)} lines.", limits)
        builder.add("document", "text", content.get("text", ""), encoding=content.get("encoding"))
    elif kind == "csv":
        rows = content.get("rows", [])
        builder = _Builder(f"CSV table with {len(rows)} returned rows and delimiter {content.get('delimiter')!r}.", limits)
        for locator, section_kind, text, metadata in csv_sections(content):
            builder.add(locator, section_kind, text, **metadata)
    elif kind == "json":
        builder = _Builder("JSON structured data.", limits)
        if "value" in content:
            builder.add("json", "structured_data", json.dumps(content["value"], ensure_ascii=False, indent=2))
            if content.get("comments"):
                builder.add("json:comments", "comments", chr(10).join(content["comments"]))
        else:
            builder.add("json", "bounded_source", content.get("text", ""))
    elif kind == "docx":
        builder = _Builder(
            f"DOCX accepted view with {content.get('page_count', 0)} inferred pages, "
            f"{len(content.get('footnotes', []))} footnotes, {len(content.get('tracked_changes', []))} revisions "
            f"and {len(content.get('comment_threads', []))} comment threads.",
            limits,
        )
        typography = content.get("native_typography")
        if isinstance(typography, dict) and typography.get("runs"):
            builder.add("document:typography", "native_docx_typography", docx_typography_text(typography))
        for section in content.get("sections", []):
            for variant, payload in section.get("headers", {}).items():
                builder.add(
                    f"header:{section.get('section')}:{variant}", "header", payload.get("text", ""),
                    section=section.get("section"), variant=variant,
                )
        for page in content.get("pages", []):
            builder.add(
                f"page:{page.get('page')}", "markdown_html_page",
                page.get("markdown", page.get("text", "")), method=page.get("method"),
            )
        builder.add("document:paragraphs", "native_paragraphs", "\n".join(
            str(paragraph.get("text", "")) for paragraph in content.get("paragraphs", [])
            if isinstance(paragraph, dict)))
        for index, table in enumerate(content.get("tables", [])):
            number = table.get("index")
            if type(number) is not int or number < 0:
                number = index
            builder.add(f"table:{number}", "native_table", _rows(table.get("rows", [])))
        for section in content.get("sections", []):
            for variant, payload in section.get("footers", {}).items():
                builder.add(
                    f"footer:{section.get('section')}:{variant}", "footer", payload.get("text", ""),
                    section=section.get("section"), variant=variant,
                )
        for note in content.get("footnotes", []):
            builder.add(
                f"footnote:{note.get('id')}", "footnote", note.get("text", ""),
                page=note.get("page"), references=note.get("references"),
            )
        for revision in content.get("tracked_changes", []):
            builder.add(
                f"revision:{revision.get('id')}", "tracked_change", revision.get("text") or revision.get("type", ""),
                revision_type=revision.get("type"), author=revision.get("author"), date=revision.get("date"),
                page=revision.get("page"), accepted_view_effect=revision.get("accepted_view_effect"),
                format_before=revision.get("format_before"), format_after=revision.get("format_after"),
                format_delta=revision.get("format_delta"),
            )
        for thread in content.get("comment_threads", []):
            comment_lines = []
            for item in thread.get("comments", []):
                parent = f" (reply to {item.get('parent_id')})" if item.get("parent_id") is not None else ""
                comment_lines.append(
                    f"{'  ' * item.get('reply_depth', 0)}{item.get('author') or 'unknown'}{parent}: {item.get('text', '')}"
                )
            comments = "\n".join(comment_lines)
            builder.add(
                f"comment:{thread.get('thread_id')}", "comment_thread",
                f"Commented text: {thread.get('commented_text', '')}\n{comments}", page=thread.get("page"),
                page_start=thread.get("page_start"), page_end=thread.get("page_end"), anchor=thread.get("anchor"),
            )
    elif kind == "pptx":
        builder = _Builder(f"PPTX presentation with {content.get('slide_count', 0)} slides.", limits)
        summary = presentation_summary(content.get("slides", []), content.get("slide_count"))
        if summary is not None:
            builder.add("presentation:summary", "presentation_summary", summary["text"])
        for slide in content.get("slides", []):
            text = "\n".join(filter(None, (_office_text(shape) for shape in slide.get("shapes", []))))
            if slide.get("notes"):
                text += f"\n\nSpeaker notes:\n{slide['notes']}"
            builder.add(f"slide:{slide.get('slide')}", "slide", text, has_transition=slide.get("has_transition_xml"), has_timing=slide.get("has_timing_xml"))
    elif kind == "xlsx":
        sheets = content.get("sheets", [])
        builder = _Builder(f"XLSX workbook with {len(sheets)} returned sheets.", limits)
        for sheet in sheets:
            builder.add(f"sheet:{sheet.get('title')}", "worksheet", worksheet_text(sheet),
                        dimensions=sheet.get("dimensions"))
    elif kind == "pdf":
        builder = _Builder(f"PDF with {content.get('page_count', 0)} pages.", limits)
        for page in content.get("pages", []):
            table_text = "\n\n".join(_rows(table.get("rows", [])) for table in page.get("tables", []))
            # Table-heavy pages carry row-preserving text (see pdf_layout).
            body = page.get("layout_text") or page.get("text", "")
            text = body + (f"\n\nDetected tables:\n{table_text}" if table_text else "")
            builder.add(f"page:{page.get('page')}", "page", text, size_points=page.get("size_points"))
    elif kind == "eml":
        headers = content.get("headers", {})
        builder = _Builder(f"Email from {headers.get('From', 'unknown')} with subject {headers.get('Subject', '')!r}.", limits)
        builder.add("message:headers", "headers", {key: headers.get(key) for key in ("From", "To", "Cc", "Date", "Subject", "Message-ID") if headers.get(key)})
        for index, body in enumerate(content.get("bodies", []), 1):
            builder.add(body.get("locator") or f"message:body:{index}", body.get("content_type", "body"), body.get("text", ""))
        for index, attachment in enumerate(content.get("attachments", []), 1):
            builder.add(f"message:attachment:{index}", "attachment_metadata", attachment)
    elif kind == "ics":
        components = content.get("components", [])
        builder = _Builder(f"Calendar with {len(components)} returned components.", limits)
        for index, component in enumerate(components, 1):
            builder.add(f"calendar:{component.get('type')}:{index}", "calendar_component",
                        calendar_markdown({"calendars": [component]}) if component.get("property_items")
                        else component.get("properties", {}))
    elif kind == "ipynb":
        cells = content.get("cells", [])
        builder = _Builder(f"Notebook with {len(cells)} returned cells; cells were not executed.", limits)
        if "cells" not in content and content.get("text"):
            # Oversized notebooks are not JSON-decoded; keep the bounded raw source
            # as one honest partial unit instead of silently publishing no body.
            builder.add("notebook", "bounded_source", content.get("text", ""))
        for cell in cells:
            output = _json(cell.get("outputs", [])) if cell.get("outputs") else ""
            text = cell.get("source", "") + (f"\n\nStored outputs:\n{output}" if output else "")
            builder.add(f"cell:{cell.get('index')}", cell.get("cell_type", "cell"), text, execution_count=cell.get("execution_count"))
    elif kind == "sqlite":
        schema = content.get("schema", [])
        builder = _Builder(f"SQLite database with {len(schema)} returned schema objects; opened read-only.", limits)
        builder.add("sqlite:sampling", "coverage", {"sampling": content.get("sampling"),
                    "inspection": content.get("inspection")})
        for item in schema:
            text = _json({"sampling": item.get("sampling"), "sql": item.get("sql"),
                          "columns": item.get("columns"), "sample_rows": item.get("sample_rows")})
            builder.add(f"sqlite:{item.get('type')}:{item.get('name')}", "database_object", text,
                        sampling=item.get("sampling"))
    elif kind in {"npy", "npz"}:
        members = content.get("arrays") or [content]
        builder = _Builder(f"NumPy {kind.upper()} metadata for {len(members)} array(s); unsafe object payloads are not loaded.", limits)
        for index, item in enumerate(members, 1):
            metadata = {key: value for key, value in item.items() if key not in {"values", "sample"}}
            sample = item.get("values", item.get("sample"))
            text = _json(metadata) + (f"\nSample values:\n{_json(sample)}" if sample is not None else "")
            builder.add(f"array:{item.get('name', index)}", "array_metadata", text)
    elif kind in {"pkl", "pt", "pth"}:
        builder = _Builder(f"{kind.upper()} safe static inspection; payload was not deserialized.", limits)
        metadata = {key: value for key, value in content.items() if key not in {"opcodes", "pickle_scan"}}
        builder.add("container", "binary_metadata", metadata)
        scan = content.get("pickle_scan") or {"opcodes": content.get("opcodes", [])}
        builder.add("pickle:opcodes", "pickle_opcode_summary", scan)
    elif kind in {"gif", "jpeg", "jpg", "png"}:
        builder = _Builder(f"{kind.upper()} image metadata; no OCR or captioning was run.", limits)
        builder.add("image", "image_metadata", content)
    elif kind in {"mp3", "mp4", "mkv", "wav"}:
        builder = _Builder(f"{kind.upper()} container and stream metadata from ffprobe.", limits)
        builder.add("media:format", "container_metadata", content.get("format", content))
        for index, stream in enumerate(content.get("streams", [])):
            builder.add(f"media:stream:{index}", stream.get("codec_type", "stream"), stream)
    elif kind == "bin":
        builder = _Builder("Opaque binary; payload was not interpreted.", limits)
        fingerprint = content.get("fingerprint", {})
        prefix = content.get("prefix_hex", "")
        spaced_prefix = " ".join(prefix[index:index + 2] for index in range(0, len(prefix), 2))
        lines = [f"Inspection: {content.get('inspection', 'metadata_only')}"]
        if fingerprint.get("value"):
            lines.append(
                f"Fingerprint ({fingerprint.get('algorithm', 'unknown')}, {fingerprint.get('scope', 'unknown')}): "
                f"{fingerprint['value']}"
            )
        if fingerprint.get("bytes_read") is not None:
            lines.append(f"Fingerprint bytes read: {fingerprint['bytes_read']}")
        if spaced_prefix:
            lines.append(f"Prefix ({len(prefix) // 2} bytes, hex): {spaced_prefix}")
        builder.add("binary", "binary_summary", "\n".join(lines))
    else:
        builder = _Builder(f"{kind.upper()} parsed content.", limits)
        builder.add("content", "structured_data", content)
    return builder.finish()
