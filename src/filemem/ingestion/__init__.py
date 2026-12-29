"""Cheap, deterministic extraction. No model, network, or executable parser."""

from dataclasses import dataclass, replace
from datetime import timezone
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path
from typing import BinaryIO
import mimetypes
import re
import tempfile

from filemem.ingestion.capabilities import CAPABILITIES, IsolatedLocalProcessor
from filemem.ingestion.sandbox.formats import eml_attachment
from filemem.ingestion.portable.adapter import parse_portable_snapshot

# Explicit format support, never execute/import source code or evaluate markup.
TEXT_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".xml",
        ".html",
        ".htm",
        ".css",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".py",
        ".pyi",
        ".sh",
        ".bash",
        ".log",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".java",
        ".go",
        ".rs",
        ".sql",
    }
)
TEXT_NAMES = frozenset({"README", "LICENSE", "Makefile", "Dockerfile"})
# Audio containers decoded by the isolated audio worker, never by the text path.
AUDIO_SUFFIXES = frozenset({".wav", ".mp3"})
# Image containers handled by the deterministic probe (and optional vision) layer.
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})
# Video containers handled by the deterministic container probe; media is never decoded.
VIDEO_SUFFIXES = frozenset({".mp4", ".m4v", ".mov", ".webm", ".mkv"})


def supports(path: Path) -> bool:
    return (
        path.suffix.lower()
        in TEXT_SUFFIXES
        | AUDIO_SUFFIXES
        | IMAGE_SUFFIXES
        | {"." + kind for kind in CAPABILITIES}
        or path.name in TEXT_NAMES
    )


@dataclass(frozen=True)
class TextExtraction:
    text: str
    extractor: str = "builtin.utf8"
    extractor_version: str = "1"
    media_type: str = "text/plain"
    locator_kind: str = "line"
    segments: tuple = ()
    annotations: tuple = ()
    warnings: tuple = ()
    # Informational cautions do not imply incomplete extraction coverage.
    notices: tuple = ()


LAYOUT_SPACES = str.maketrans(dict.fromkeys(
    "\u00a0\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u202f\u205f\u3000", " "))


def normalize_layout_spaces(extraction: TextExtraction) -> TextExtraction:
    """Map layout no-break and fixed-width spaces in parsed text to U+0020.

    PDF and Office text layers often space every word with U+00A0.
    The model tokenizer splits those into separate tokens (a
    22-token clause became 45), so models misread complete clauses as cut off.
    One character maps to one, so line numbers, offsets and segment spans are
    unchanged. Raw UTF-8 text files keep their exact characters.
    """
    if extraction.extractor == "builtin.utf8":
        return extraction
    text = extraction.text.translate(LAYOUT_SPACES)
    if text == extraction.text:
        return extraction
    segments = tuple(
        {**segment, "text": segment["text"].translate(LAYOUT_SPACES)}
        if isinstance(segment, dict) and isinstance(segment.get("text"), str) else segment
        for segment in extraction.segments
    )
    return replace(extraction, text=text, segments=segments)


def extract_binary(path: Path, data: bytes | BinaryIO) -> TextExtraction:
    """Extract bounded bytes or an application-owned seekable PDF snapshot."""
    kind = path.suffix.lower().lstrip(".")
    capability = CAPABILITIES[kind]
    processor = IsolatedLocalProcessor()
    if isinstance(data, bytes):
        if len(data) > capability.max_input_bytes:
            from filemem.errors import FileMemError

            raise FileMemError("Parser input exceeds its byte limit.", "parser_error", 1)
        with tempfile.TemporaryFile() as snapshot:
            snapshot.write(data)
            snapshot.flush()
            snapshot.seek(0)
            result = processor.process(capability, snapshot)
    else:
        result = processor.process(capability, data)
    segments = tuple(result["segments"])
    body = "\n".join(
        f"[{item['locator']}]\n{item['text']}"
        for item in segments
        if item["text"].strip()
    )
    # Append the file name so lexical search can match a file by name even when
    # the body never mentions it. This is plain searchable text appended after
    # the real segments, so content locators and line numbers are unchanged.
    text = f"{body}\n[name]\n{path.name}" if body else f"[name]\n{path.name}"
    return TextExtraction(
        text,
        "builtin." + kind,
        capability.version,
        capability.media_type,
        "extracted_line",
        segments,
        tuple(result["annotations"]),
        tuple(result["warnings"]),
    )


def extract_portable_snapshot(
    path: Path,
    data: bytes,
    *,
    metadata_files: tuple[str, ...] = (),
) -> TextExtraction:
    """Adapt one sandboxed portable-parser snapshot to the legacy text contract."""

    extraction = parse_portable_snapshot(data, path.suffix, metadata_files=metadata_files)
    segments = tuple(
        {"locator": unit.locator, "text": unit.text, **unit.fields} for unit in extraction.units
    )
    body = "\n".join(
        f"[{item['locator']}]\n{item['text']}" for item in segments if item["text"].strip()
    )
    text = f"{body}\n[name]\n{path.name}" if body else f"[name]\n{path.name}"
    all_warnings = tuple(extraction.coverage.get("warnings", ()))
    coverage_markers = (
        "skipped", "omitted", "truncated", "partial", "failed", "unavailable",
        "limit", "timeout", "inspection incomplete", "not parsed", "bounded",
        "pymupdf is unavailable", "mammoth is unavailable", "parser is unavailable",
    )
    warnings = tuple(
        item for item in all_warnings
        if any(marker in item.lower() for marker in coverage_markers)
    )
    notices = tuple(item for item in all_warnings if item not in warnings)
    return TextExtraction(
        text,
        "portable." + path.suffix.lower().lstrip("."),
        str(extraction.producer.get("parser_version", "5"))
        + (".filemem6" if path.suffix.lower() == ".docx" else
           ".filemem9" if path.suffix.lower() == ".ics" else
           ".filemem6" if path.suffix.lower() == ".eml" else
           ".filemem4" if path.suffix.lower() == ".pptx" else ".filemem3")
        + (".projection1" if extraction.coverage.get("text_projection_truncated") else ""),
        mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        "extracted_line",
        segments,
        tuple(_portable_annotations(path, extraction.root)),
        warnings,
        notices,
    )


def portable_pdf_name_shell(path, text):
    """Recognize the portable parser's projected filename when no PDF text exists."""
    path = Path(path)
    return path.suffix.casefold() == ".pdf" and text == f"[name]\n{path.name}"


def _portable_annotations(path: Path, root: dict) -> tuple[dict, ...]:
    """Adapt source-grounded native metadata into the shared event ledger."""
    suffix = path.suffix.lower()
    content = root.get("content")
    if not isinstance(content, dict):
        return ()
    if suffix == ".csv":
        rows = content.get("rows")
        return ({"kind": "csv_records", "rows": rows},) if isinstance(rows, list) else ()
    if suffix == ".eml":
        headers = content.get("headers")
        if not isinstance(headers, dict):
            return ()

        def header(name):
            return next(
                (value for key, value in headers.items() if str(key).casefold() == name.casefold()),
                None,
            )

        try:
            moment = parsedate_to_datetime(str(header("Date")))
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            message_date = moment.astimezone(timezone.utc).isoformat()
        except (TypeError, ValueError, OverflowError):
            message_date = None
        actors = []
        annotations = [{
            "kind": "email_event",
            "locator": "message:headers",
            "date": message_date,
            "subject": str(header("Subject") or "")[:500] or None,
            "actors": actors,
            "message_id": str(header("Message-ID") or "")[:256] or None,
        }]
        seen_entities = set()
        entity_truncated = False
        for name in ("From", "To", "Cc", "Bcc"):
            values = [value for key, value in headers.items() if str(key).casefold() == name.casefold()]
            for display, address in getaddresses([str(value) for value in values]):
                address = address.strip().casefold()
                if not address or "@" not in address:
                    continue
                if address not in actors:
                    actors.append(address)
                entity_key = (address, display.strip(), name.casefold())
                if entity_key in seen_entities:
                    continue
                if len(seen_entities) >= 64:
                    entity_truncated = True
                    continue
                seen_entities.add(entity_key)
                annotations.append({
                    "kind": "entity",
                    "entity_kind": "email",
                    "address": address,
                    "display": display.strip() or None,
                    "locator": "message:headers",
                    "role": name.casefold(),
                })
        annotations[0]["actors"] = actors[:64]
        if entity_truncated:
            annotations.append({"kind": "entity_coverage", "complete": False,
                                "reason": "entity_limit", "locator": "message:headers"})
        return tuple(annotations)

    if suffix == ".ics":
        components = content.get("components")
        if not isinstance(components, list):
            return ()
        annotations = []
        for zone in components:
            if not isinstance(zone, dict) or str(zone.get("type") or "").upper() != "VTIMEZONE":
                continue

            def zone_values(node, name):
                properties = node.get("properties") if isinstance(node.get("properties"), dict) else {}
                values = next((value for key, value in properties.items() if str(key).upper() == name), [])
                return [str(value) for value in values] if isinstance(values, list) else []

            observances = []
            for part in zone.get("children") or []:
                if not isinstance(part, dict) or str(part.get("type") or "").upper() not in {"STANDARD", "DAYLIGHT"}:
                    continue
                first = lambda name: (zone_values(part, name) or [None])[0]
                observances.append({
                    "type": str(part["type"]).upper(), "dtstart": first("DTSTART"),
                    "offset_from": first("TZOFFSETFROM"), "offset_to": first("TZOFFSETTO"),
                    "rrule": first("RRULE"),
                    "rdate": [value for item in zone_values(part, "RDATE") for value in item.split(",") if value],
                })
            tzids = zone_values(zone, "TZID")
            annotations.append({"kind": "calendar_timezone", "tzid": tzids[0] if len(tzids) == 1 else None,
                                "observances": observances[:64]})
        for index, component in enumerate(components, 1):
            if not isinstance(component, dict):
                continue
            component_type = str(component.get("type") or "").upper()
            if component_type not in {"VEVENT", "VTODO", "VJOURNAL"}:
                continue
            properties = component.get("properties")
            properties = properties if isinstance(properties, dict) else {}
            items = component.get("property_items")
            items = items if isinstance(items, list) else []

            def property_values(name):
                return next(
                    (value for key, value in properties.items() if str(key).upper() == name),
                    [],
                )

            def all_properties(name):
                values = property_values(name)
                return values if isinstance(values, list) else []

            def first_property(name):
                values = all_properties(name)
                return values[0] if values else None

            def joined_properties(name):
                values = all_properties(name)
                return ",".join(str(value) for value in values) if values else None

            def moment(name):
                item = next(
                    (entry for entry in items if isinstance(entry, dict) and entry.get("name") == name),
                    None,
                )
                times = item.get("times") if isinstance(item, dict) else None
                if isinstance(times, list) and times and isinstance(times[0], dict):
                    return times[0].get("value")
                return first_property(name)

            def time_contexts(name):
                return [time for entry in items
                        if isinstance(entry, dict) and entry.get("name") == name
                        for time in entry.get("times", []) if isinstance(time, dict)]

            uid = first_property("UID")
            locator = f"calendar:{component_type}:{uid or index}"
            recurrence_id = moment("RECURRENCE-ID")
            if recurrence_id:
                locator += f"/recurrence:{recurrence_id}"
            recurrence_item = next((entry for entry in items if isinstance(entry, dict)
                                    and entry.get("name") == "RECURRENCE-ID"), {})
            recurrence_parameters = recurrence_item.get("parameters") or {}
            recurrence_range = recurrence_parameters.get("RANGE")
            if isinstance(recurrence_range, list):
                recurrence_range = recurrence_range[0] if recurrence_range else None
            annotations.append({
                "kind": "calendar_event",
                "component": component_type,
                "locator": locator,
                "uid": uid,
                "summary": first_property("SUMMARY"),
                "location": first_property("LOCATION"),
                "start": moment("DTSTART"),
                "end": moment("DTEND") or moment("DUE"),
                "calendar_times": {
                    "start": time_contexts("DTSTART"),
                    "end": time_contexts("DTEND") or time_contexts("DUE"),
                    "recurrence_id": time_contexts("RECURRENCE-ID"),
                    "rdate": time_contexts("RDATE"),
                    "exdate": time_contexts("EXDATE"),
                },
                "calendar_has_vtimezone": any(isinstance(c, dict) and c.get("type") == "VTIMEZONE" for c in components),
                "status": str(first_property("STATUS") or "").upper() or None,
                "recurrence_id": recurrence_id,
                "recurrence_range": recurrence_range,
                "recurring": first_property("RRULE") is not None,
                "rrule": first_property("RRULE"),
                "rdate": joined_properties("RDATE"),
                "exdate": joined_properties("EXDATE"),
            })
            seen_addresses = set()
            entity_truncated = False
            for item in items:
                if not isinstance(item, dict) or item.get("name") not in {"ORGANIZER", "ATTENDEE"}:
                    continue
                address = str(item.get("value") or "").strip()
                if address.casefold().startswith("mailto:"):
                    address = address[7:]
                address = address.split(";", 1)[0].strip().casefold()
                entity_key = (address, item.get("name"))
                if "@" in address and entity_key not in seen_addresses:
                    if len(seen_addresses) >= 64:
                        entity_truncated = True
                        continue
                    seen_addresses.add(entity_key)
                    parameters = item.get("parameters")
                    display_values = parameters.get("CN") if isinstance(parameters, dict) else None
                    annotations.append({
                        "kind": "entity",
                        "entity_kind": "email",
                        "address": address,
                        "display": display_values[0] if isinstance(display_values, list) and display_values else None,
                        "locator": locator,
                        "role": item["name"].casefold(),
                    })
            if entity_truncated:
                annotations.append({"kind": "entity_coverage", "complete": False,
                                    "reason": "entity_limit", "locator": locator})
        return tuple(annotations)

    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".gif"}:
        return ()
    exif = content.get("exif_named")
    exif = exif if isinstance(exif, dict) else {}
    gps = content.get("gps")
    gps = gps if isinstance(gps, dict) else {}
    latitude = gps.get("latitude", root.get("latitude"))
    longitude = gps.get("longitude", root.get("longtitude"))
    captured = exif.get("DateTimeOriginal") or exif.get("DateTime")
    if not captured:
        return ()
    place = root.get("location")
    if not place and latitude is not None and longitude is not None:
        place = f"{latitude}, {longitude}"
    return ({
        "kind": "media_captured",
        "date": str(captured),
        "place": str(place)[:500] if place else None,
        "latitude": latitude,
        "longitude": longitude,
        "locator": "image:metadata",
        "fidelity": "R0",
    },)


def extract(path: Path, text: str) -> TextExtraction:
    """Accept already safely decoded bytes; preserve text, including newlines.

    Structured formats are raw text, not semantic parsing/rendering. Future
    parsers must declare their own locators, bounds and security boundary.
    """
    if not supports(path):
        raise ValueError("Unsupported extraction format")
    return TextExtraction(text)


def metadata(
    path: Path,
    *,
    size_bytes: int,
    modified: str = "",
    created: str = "",
    observed_at: str = "",
) -> TextExtraction:
    """Index only operating-system metadata; the file body is never opened.

    Used as the default for formats with no content extractor so the catalog
    stays searchable without guessing content or claiming extraction coverage.
    """
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    fields = [
        ("name", path.name),
        ("extension", path.suffix.lower() or "(none)"),
        ("media_type", media_type),
        ("size_bytes", str(size_bytes)),
    ]
    if modified:
        fields.append(("modified", modified))
    if created:
        fields.append(("created", created))
    if observed_at:
        fields.append(("observed_at", observed_at))
    text = "\n".join(f"{key}: {value}" for key, value in fields)
    notice = (
        "No content extractor exists for this format; only operating-system "
        "metadata (name, extension, size and timestamps) is indexed. The file "
        "body was not read and is not evidence of its contents."
    )
    return TextExtraction(
        text,
        "builtin.metadata",
        "1",
        media_type,
        "metadata",
        (),
        (),
        (),
        (notice,),
    )


UNIT_BOUNDARY = re.compile(r"(?:page|slide):\d+$")


def unit_boundaries(segments) -> tuple:
    """First flattened line of each page/slide unit after the first one.

    Only coarse document units restart a chunk window: rows, cells and time
    spans stay on the baseline grid so their indexes do not fragment.
    """
    return tuple(
        start for item, start, _end, _lines in text_segment_spans(segments or ())
        if start > 1 and UNIT_BOUNDARY.fullmatch(str(item.get("locator") or ""))
    )


def chunks(text: str, boundaries=()):
    """Baseline line windows; bounded pieces retain original line locations.

    A window never crosses a supplied unit boundary (1-based first line of a
    page/slide), so each chunk's primary locator describes all of its text.
    Without boundaries this is the original 32-line grid.
    """
    lines = text.splitlines()
    starts = sorted({0, *(b - 1 for b in boundaries if 1 < b <= len(lines))})
    for unit_start, unit_end in zip(starts, [*starts[1:], len(lines)]):
        for offset in range(unit_start, unit_end, 32):
            stop = min(offset + 32, unit_end)
            block = "\n".join(lines[offset:stop])
            for piece in range(0, len(block), 4000):
                yield offset, piece, offset + 1, stop, block[piece : piece + 4000]


def locator_for_line(segments, line: int):
    """Native locator of the segment covering a flattened extracted-text line.

    The flattened text is the same ``[locator]\\n<text>`` join produced by
    ``extract_binary`` and the audio path, so a line maps deterministically back
    to a segment and a chunk can report its primary native locator without the
    parser re-running. Returns ``None`` for plain text or OS-metadata rows.
    """
    for item, start, end, _ in text_segment_spans(segments):
        if start <= line <= end:
            return item.get("locator")
    return None


def text_segment_spans(segments):
    """Project parser units onto the indexed line space, including each marker."""
    current = 1
    for item in segments:
        text = item.get("text", "")
        if not text.strip():
            continue
        lines = text.splitlines()
        end = current + len(lines)
        yield item, current, end, lines
        current = end + 1


def native_fields(locator: str) -> dict:
    """Parse only deterministic coordinates encoded by a native locator."""
    value = str(locator or "")
    if match := re.fullmatch(r"page:(\d+)", value):
        return {"page": int(match.group(1))}
    if match := re.match(r"slide:(\d+)", value):
        fields = {"slide": int(match.group(1))}
        for name, number in re.findall(r"(?:^|/)(shape|paragraph):(\d+)", value):
            fields[name] = int(number)
        return fields
    if match := re.fullmatch(r"sheet:(.+)!row:(\d+)", value):
        return {"sheet": match.group(1), "row": int(match.group(2))}
    if match := re.fullmatch(r"cell:(\d+)", value):
        return {"cell": int(match.group(1))}
    if match := re.search(r"(?:time|subtitle):(?:\d+:)?([0-9.]+)-([0-9.]+)s$", value):
        return {"start_seconds": float(match.group(1)), "end_seconds": float(match.group(2))}
    if match := re.fullmatch(r"video:(\d+(?:\.\d+)?)s", value):
        return {"time_seconds": float(match.group(1))}
    if match := re.fullmatch(r"video:(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s", value):
        return {
            "start_seconds": float(match.group(1)),
            "end_seconds": float(match.group(2)),
        }
    if match := re.fullmatch(r"image:block:(\d+)", value):
        return {"block": int(match.group(1))}
    if match := re.fullmatch(
        r"image/region:(\d+(?:\.\d+)?),(\d+(?:\.\d+)?),"
        r"(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)",
        value,
    ):
        return {
            "x0": float(match.group(1)),
            "y0": float(match.group(2)),
            "x1": float(match.group(3)),
            "y1": float(match.group(4)),
        }
    if match := re.fullmatch(r"calendar:([^:]+):(.+)", value):
        return {"component": match.group(1), "uid": match.group(2)}
    if value.startswith("message:"):
        return {"message_part": value.removeprefix("message:")}
    if match := re.fullmatch(r"line:(\d+)-(\d+)", value):
        return {"start_line": int(match.group(1)), "end_line": int(match.group(2))}
    return {}
