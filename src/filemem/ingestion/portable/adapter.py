"""Adapt the portable parser contract into FileMem's native evidence units.

The portable parser owns format decoding.  FileMem owns source identity, memory,
coverage and publication.  This module is deliberately pure at the adapter
boundary so parser JSON can be tested without opening a source or calling a
model.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

from filemem.errors import FileMemError
from filemem.ingestion.portable.process import parse_snapshot


@dataclass(frozen=True)
class PortableUnit:
    """One native unit plus the structured fields needed by retrieval/certification."""

    id: str
    locator: str
    locator_kind: str
    text: str
    fields: dict[str, Any]
    warnings: tuple[str, ...]
    reliability: dict[str, Any]


@dataclass(frozen=True)
class PortableExtraction:
    """Portable parser result after conversion to FileMem's ingestion vocabulary."""

    root: dict[str, Any]
    units: tuple[PortableUnit, ...]
    coverage: dict[str, Any]
    producer: dict[str, Any]


def parse_portable_snapshot(
    data: bytes | bytearray,
    suffix: str,
    *,
    metadata_files: tuple[str, ...] = (),
    timeout: float = 60,
) -> PortableExtraction:
    """Parse an already-authorized snapshot and adapt it into FileMem memory."""

    result = parse_snapshot(
        data, suffix, metadata_files=metadata_files, timeout=timeout,
    )
    result = {
        **result,
        "content_hash": hashlib.sha256(data).hexdigest(),
    }
    return adapt_portable_result(result)


def _text_sections(content: Any) -> Iterable[tuple[str, str, dict[str, Any]]]:
    if isinstance(content, list):
        for index, item in enumerate(content):
            if not isinstance(item, dict):
                continue
            locator = _locator_from_item(item, index)
            text = _item_text(item)
            if text:
                yield locator, text, item
        return
    if isinstance(content, dict):
        llm = content.get("llm")
        has_projection = isinstance(llm, dict) and isinstance(llm.get("sections"), list)
        sheets_by_locator = {
            f"sheet:{sheet.get('title')}": sheet
            for sheet in content.get("sheets", []) if isinstance(sheet, dict)
        } if isinstance(content.get("sheets"), list) else {}
        native_by_locator = dict(sheets_by_locator)
        for page in content.get("pages", []):
            if isinstance(page, dict):
                native_by_locator[f"page:{page.get('page')}"] = page
        for index, table in enumerate(content.get("tables", [])):
            if isinstance(table, dict):
                number = table.get("index")
                if type(number) is not int or number < 0:
                    number = index
                native_by_locator[f"table:{number}"] = {**table, "kind": "native_table", "index": number}
        paragraphs = content.get("paragraphs")
        if isinstance(paragraphs, list):
            native_by_locator["document:paragraphs"] = {"paragraphs": paragraphs}
        attachments = content.get("attachments")
        if isinstance(attachments, list) and isinstance(content.get("headers"), dict):
            for number, attachment in enumerate(attachments, 1):
                if isinstance(attachment, dict):
                    native_by_locator[f"message:attachment:{number}"] = {
                        "attachment": {key: attachment.get(key) for key in (
                            "locator", "filename", "content_type", "size", "sha256",
                            "disposition", "content_id", "content_parsed")},
                    }
        typography = content.get("native_typography")
        if isinstance(typography, dict) and typography.get("runs"):
            native_by_locator["document:typography"] = typography
            from portable_file_parser.views.llm import docx_typography_text

            text = docx_typography_text(typography)
            if not has_projection:
                yield "document:typography", text, typography
        slides_by_locator = {}
        slides = content.get("slides")
        if isinstance(slides, list):
            for index, slide in enumerate(slides):
                if isinstance(slide, dict):
                    locator = f"slide:{slide.get('slide', index + 1)}"
                    slides_by_locator[locator] = slide
            summary = _pptx_presentation_summary(slides, content.get("slide_count"))
            if summary is not None:
                native_by_locator["presentation:summary"] = summary["fields"]
                if not has_projection:
                    yield "presentation:summary", summary["text"], summary["fields"]
        for key, prefix in (("pages", "page"), ("slides", "slide"), ("sheets", "sheet")):
            if has_projection:
                continue
            units = content.get(key)
            if isinstance(units, list):
                for index, item in enumerate(units):
                    if not isinstance(item, dict):
                        continue
                    locator = f"{prefix}:{item.get('page', item.get('slide', item.get('title', index + 1)))}"
                    text = _item_text(item)
                    if not text and isinstance(item.get("rows"), list):
                        text = _rows_text(item["rows"])
                    if text:
                        yield locator, text, item
        tables = content.get("tables")
        if isinstance(tables, list) and not has_projection:
            for index, table in enumerate(tables):
                if not isinstance(table, dict):
                    continue
                rows = table.get("rows")
                text = _rows_text(rows) if isinstance(rows, list) else ""
                if not text:
                    text = str(table.get("text") or "").strip()
                if text:
                    table_index = table.get("index")
                    if type(table_index) is not int or table_index < 0:
                        table_index = index
                    fields = {**table, "kind": "native_table", "index": table_index}
                    yield f"table:{table_index}", text, fields
        paragraphs = content.get("paragraphs")
        if isinstance(paragraphs, list) and not has_projection:
            text = "\n".join(
                str(item.get("text", "")).strip()
                for item in paragraphs
                if isinstance(item, dict) and str(item.get("text", "")).strip()
            )
            if text:
                yield "document:paragraphs", text, {"paragraphs": paragraphs}
        if has_projection:
            for index, section in enumerate(llm["sections"]):
                if not isinstance(section, dict):
                    continue
                locator = str(section.get("locator") or f"section:{index}")
                text = str(section.get("text") or "").strip()
                if text:
                    slide = slides_by_locator.get(locator, {})
                    # Keep the parser's compact, deterministic slide-style fields
                    # alongside the matching text unit; never copy shape payloads.
                    fields = {**native_by_locator.get(locator, {}), **section}
                    for key in (
                        "slide", "typography", "bold_counts", "title_bold_counts",
                        "transitions", "effects", "has_transition_xml", "has_timing_xml",
                    ):
                        if key in slide:
                            fields[key] = slide[key]
                    fields["slide_count"] = len(slides_by_locator)
                    yield locator, text, fields
        text = content.get("text")
        if (isinstance(text, str) and text.strip()
                and not (isinstance(llm, dict) and isinstance(llm.get("sections"), list))):
            yield "document:text", text.strip(), content
        return
    if isinstance(content, str) and content.strip():
        yield "document:text", content.strip(), {}


def _pptx_presentation_summary(
    slides: list[Any], declared_slide_count: Any,
) -> dict[str, Any] | None:
    from portable_file_parser.views.llm import presentation_summary

    return presentation_summary(slides, declared_slide_count)


def _locator_from_item(item: dict[str, Any], index: int) -> str:
    for key, prefix in (("page", "page"), ("slide", "slide"), ("sheet", "sheet")):
        if key in item:
            value = item[key]
            return f"{prefix}:{value}"
    return str(item.get("locator") or f"unit:{index}")


def _item_text(item: dict[str, Any]) -> str:
    for key in ("text", "markdown", "html", "content"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _rows_text(rows: list[Any]) -> str:
    values = []
    for row in rows:
        if isinstance(row, list):
            values.append(" | ".join(str(cell.get("value", "")) if isinstance(cell, dict) else str(cell) for cell in row))
        elif isinstance(row, dict):
            values.append(" | ".join(str(cell.get("value", "")) if isinstance(cell, dict) else str(cell) for cell in row.values()))
    return "\n".join(value for value in values if value.strip())


def _reliability(fields: dict[str, Any]) -> dict[str, Any]:
    scan = fields.get("scan_classification")
    if not isinstance(scan, dict):
        scan = {}
    images = fields.get("images")
    tables = fields.get("tables")
    return {
        "text_layer_reliable": not bool(scan.get("is_scanned"))
        and scan.get("inspection_complete", True) is not False,
        "scan": scan,
        "has_picture": bool(fields.get("image_marker_count") or images),
        "has_table": bool(fields.get("table") or tables),
        "table_inspection_complete": fields.get("table_inspection_complete", True),
        "page_boundary_inferred": bool(fields.get("page_boundary_inferred")),
    }


def adapt_portable_result(result: dict[str, Any]) -> PortableExtraction:
    """Convert schema-v5 JSON to stable FileMem units without discarding fields."""

    if not isinstance(result, dict):
        raise TypeError("portable parser result must be an object")
    content = result.get("content")
    if isinstance(content, dict) and "error" in content:
        raise FileMemError("File parser failed to extract this document.", "parser_error", 1)
    source_hash = str(result.get("content_hash") or result.get("detection", {}).get("header_hex") or "")
    version = str(result.get("parser_version") or result.get("schema_version") or "unknown")
    root_id = hashlib.sha256(
        f"{result.get('path', '')}\0{source_hash}\0{version}".encode("utf-8")
    ).hexdigest()[:24]
    units: list[PortableUnit] = []
    warnings = tuple(str(item) for item in result.get("warnings", []) if item)
    projection = content.get("llm") if isinstance(content, dict) else None
    projection_truncated = isinstance(projection, dict) and projection.get("truncated") is True
    if projection_truncated:
        warnings += ("Portable text projection truncated by configured section/character limits; omitted text is not complete coverage.",)
    for index, (locator, text, fields) in enumerate(_text_sections(result.get("content"))):
        unit_id = hashlib.sha256(
            f"{root_id}\0{locator}\0{index}\0{version}".encode("utf-8")
        ).hexdigest()[:24]
        unit_warnings = warnings + tuple(
            str(item) for item in fields.get("warnings", []) if item
        )
        units.append(
            PortableUnit(
                id=unit_id,
                locator=locator,
                locator_kind=_locator_kind(locator),
                text=text,
                fields=fields,
                warnings=unit_warnings,
                reliability=_reliability(fields),
            )
        )
    coverage = {
        "status": "partial" if _has_coverage_warning(warnings) else "complete",
        "text_projection_truncated": projection_truncated,
        "unit_count": len(units),
        "warnings": list(warnings),
        "artifacts": result.get("artifacts", []),
        "attachments": result.get("attachments", []),
    }
    return PortableExtraction(
        root=result,
        units=tuple(units),
        coverage=coverage,
        producer={
            "parser": result.get("parser", "portable.unknown"),
            "parser_version": version,
            "schema_version": result.get("schema_version"),
            "detected_type": result.get("detected_type"),
        },
    )


def _has_coverage_warning(warnings: tuple[str, ...]) -> bool:
    """Distinguish incomplete extraction from informational parser warnings."""

    markers = (
        "skipped", "omitted", "truncated", "partial", "failed", "unavailable",
        "limit", "timeout", "bounded", "inspection incomplete", "not parsed",
    )
    return any(any(marker in warning.lower() for marker in markers) for warning in warnings)


def _locator_kind(locator: str) -> str:
    if locator.startswith("page:"):
        return "page"
    if locator.startswith("slide:"):
        return "slide"
    if locator.startswith("sheet:"):
        return "sheet"
    if locator.startswith(("time:", "video:", "segment:")):
        return "time"
    if locator.startswith(("message:", "mime:")):
        return "message"
    return "document"
