"""Local format implementations loaded before the worker enters its sandbox.

No source paths, application imports, network calls or attachment execution.
"""

import io
import json
import math
import posixpath
import struct
import zipfile
import xml.etree.ElementTree as ET
from datetime import timezone
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser

import icalendar


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.pieces = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        elif tag in {"p", "div", "br", "li", "tr"} and not self.hidden:
            self.pieces.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1
        elif tag in {"p", "div", "li", "tr"} and not self.hidden:
            self.pieces.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.pieces.append(data)


def _package(data, *, max_expanded_bytes=20 * 1024 * 1024):
    """Open an OOXML ZIP with shared archive limits and path safety."""
    archive = zipfile.ZipFile(io.BytesIO(data))
    entries = archive.infolist()
    names = {item.filename for item in entries}
    if len(entries) > 2000 or len(names) != len(entries):
        raise ValueError("archive_limits")
    total = 0
    for item in entries:
        if (
            item.filename.startswith("/")
            or ".." in item.filename.split("/")
            or "\\" in item.filename
        ):
            raise ValueError("unsafe_archive")
        total += item.file_size
        # Ratio test only above the size floor, as in the portable core check;
        # the aggregate cap still bounds total expansion.
        if total > max_expanded_bytes or (
            item.file_size > 8 * 1024 * 1024
            and item.file_size > max(1, item.compress_size) * 200
        ):
            raise ValueError("archive_limits")
    return archive, names


def _xml(archive, name, *, max_nodes=100000):
    raw = archive.read(name)
    if any(
        token in raw.replace(b"\x00", b"").upper()
        for token in (b"<!DOCTYPE", b"<!ENTITY")
    ):
        raise ValueError("unsafe_xml")
    root = ET.fromstring(raw)
    pending, count = [(root, 0)], 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if depth > 128 or count > max_nodes:
            raise ValueError("xml_limits")
        pending.extend((child, depth + 1) for child in node)
    return root


def eml(data):
    """Preserve headers and one alternative body; never recursively parse attachments."""
    message = BytesParser(policy=policy.default).parsebytes(data)
    segments, annotations = [], []
    warnings = [
        "Email headers are unverified source assertions; attachments are metadata only. "
        "HTML is reduced to text without fetching resources; signatures are not verified."
    ]
    headers = []
    for name in ("From", "To", "Cc", "Bcc", "Date", "Subject", "Message-ID", "In-Reply-To", "References"):
        for value in message.get_all(name, []):
            headers.append(f"{name}: {value}")
    if not headers:
        raise ValueError("missing_email_headers")
    segments.append({"locator": "message:headers", "text": "\n".join(headers)})
    try:
        message_date = parsedate_to_datetime(str(message.get("Date")))
        if message_date.tzinfo is None:
            message_date = message_date.replace(tzinfo=timezone.utc)
        message_date = message_date.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError):
        message_date = None
    participants = []
    for name in ("From", "To", "Cc", "Bcc"):
        for _, address in getaddresses([str(value) for value in message.get_all(name, [])]):
            address = address.strip().casefold()
            if address and "@" in address and address not in participants:
                participants.append(address)
    annotations.append({
        "kind": "email_event",
        "locator": "message:headers",
        "date": message_date,
        "subject": str(message.get("Subject") or "")[:500] or None,
        "actors": participants[:64],
        "message_id": str(message.get("Message-ID") or "")[:256] or None,
    })
    seen, decoded = 0, 0

    def visit(part, locator, depth):
        nonlocal seen, decoded
        seen += 1
        if depth > 32 or seen > 1000:
            raise ValueError("mime_limits")
        if part.defects:
            warnings.append(f"{locator}: malformed MIME structure; extraction may be incomplete")
        content_type = part.get_content_type()
        if part.get_content_disposition() == "attachment" or part.get_filename() or content_type == "message/rfc822":
            payload = part.get_payload(decode=True)
            annotations.append({
                "kind": "attachment", "locator": locator,
                "filename": part.get_filename(), "media_type": content_type,
                "size_bytes": len(payload) if isinstance(payload, bytes) else None,
            })
            segments.append({
                "locator": locator,
                "text": (
                    f"attachment filename={part.get_filename() or '(unnamed)'} "
                    f"media_type={content_type} "
                    f"size_bytes={len(payload) if isinstance(payload, bytes) else 'unknown'}"
                ),
                "kind": "attachment",
                "media_type": content_type,
                "filename": part.get_filename(),
                "size_bytes": len(payload) if isinstance(payload, bytes) else None,
            })
            return
        if part.is_multipart():
            children = list(part.iter_parts())
            if len(children) > 1000:
                raise ValueError("mime_limits")
            if content_type == "multipart/alternative":
                # Prefer a direct plain-text representation without losing part identity.
                candidates = [i for i, child in enumerate(children)
                              if child.get_content_disposition() != "attachment" and not child.get_filename()]
                selected = next((i for i in candidates if children[i].get_content_type() == "text/plain"),
                                candidates[-1] if candidates else None)
                warnings.append(f"{locator}: one multipart alternative selected")
                if selected is not None:
                    visit(children[selected], f"{locator}.{selected + 1}", depth + 1)
                for index, child in enumerate(children):
                    if index not in candidates:
                        visit(child, f"{locator}.{index + 1}", depth + 1)
            else:
                for index, child in enumerate(children, 1):
                    visit(child, f"{locator}.{index}", depth + 1)
            return
        if content_type not in {"text/plain", "text/html"}:
            annotations.append({"kind": "omitted_part", "locator": locator, "media_type": content_type})
            return
        raw = part.get_payload(decode=True) or b""
        decoded += len(raw)
        if decoded > 4 * 1024 * 1024:
            raise ValueError("decoded_email_limit")
        try:
            text = raw.decode(part.get_content_charset() or "ascii")
        except (LookupError, UnicodeError):
            text = raw.decode("utf-8", errors="replace")
            warnings.append(f"{locator}: unknown/invalid charset; replacement decoding used")
        if "\x00" in text:
            raise ValueError("binary_email_body")
        if content_type == "text/html":
            parser = _HTMLText()
            parser.feed(text)
            parser.close()
            text = "".join(parser.pieces)
        if text.strip():
            segments.append({"locator": locator, "text": text})

    visit(message, "mime:1", 0)
    for name in ("From", "To", "Cc", "Bcc"):
        for value in message.get_all(name, []):
            try:
                pairs = getaddresses([str(value)])
            except (TypeError, ValueError):
                continue
            for display, address in pairs:
                address = (address or "").strip().lower()
                if not address or "@" not in address:
                    continue
                annotations.append({
                    "kind": "entity", "entity_kind": "email",
                    "address": address,
                    "display": (display or "").strip() or None,
                    "locator": "message:headers",
                    "role": name.casefold(),
                })
    return segments, annotations, warnings


def eml_attachment(data, locator):
    """Return one bounded image attachment for explicit on-demand inspection.

    Ordinary :func:`eml` extraction never returns attachment bytes.  This helper
    is called only by the application-owned inspection path after live source
    and vision-grant checks.  The locator is the deterministic MIME path emitted
    by ``eml`` (for example ``mime:1.2``); nested messages and non-image parts
    remain unavailable.
    """
    if not isinstance(locator, str) or not locator.startswith("mime:"):
        raise ValueError("invalid_attachment_locator")
    message = BytesParser(policy=policy.default).parsebytes(data)
    wanted = locator
    seen = 0

    def visit(part, current, depth):
        nonlocal seen
        seen += 1
        if depth > 32 or seen > 1000:
            raise ValueError("mime_limits")
        if current == wanted:
            content_type = part.get_content_type()
            if not content_type.startswith("image/"):
                raise ValueError("attachment_not_image")
            payload = part.get_payload(decode=True)
            if not isinstance(payload, bytes) or not payload:
                raise ValueError("attachment_empty")
            if len(payload) > 32 * 1024 * 1024:
                raise ValueError("attachment_limit")
            return {
                "data": payload,
                "media_type": content_type,
                "filename": part.get_filename(),
                "locator": current,
            }
        if part.is_multipart():
            for index, child in enumerate(part.iter_parts(), 1):
                found = visit(child, f"{current}.{index}", depth + 1)
                if found is not None:
                    return found
        return None

    result = visit(message, "mime:1", 0)
    if result is None:
        raise ValueError("attachment_not_found")
    return result


def pptx(data):
    """Use presentation relationship order, not slide filenames, for native locators."""
    p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    package_r = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    segments, annotations, metadata_segments = [], [], []
    warnings = [
        "Text boxes, flattened tables, notes, explicit run formatting and slide transitions "
        "only; no rendering/OCR. Charts, images, SmartArt, master/layout text, animations "
        "and embedded objects are not evaluated. Inherited/effective formatting is not resolved."
    ]
    archive, names = _package(data, max_expanded_bytes=64 * 1024 * 1024)
    with archive:

        def xml(name):
            return _xml(archive, name, max_nodes=300000)

        def relationships(part):
            filename = posixpath.join(posixpath.dirname(part), "_rels", posixpath.basename(part) + ".rels")
            if filename not in names:
                return {}
            result = {}
            for rel in xml(filename).findall(package_r + "Relationship"):
                if rel.get("TargetMode") == "External":
                    warnings.append(f"{part}: external relationship ignored")
                    continue
                target = rel.get("Target", "")
                if not target or "\\" in target or ":" in target:
                    raise ValueError("unsafe_relationship")
                target = (
                    posixpath.normpath(target.lstrip("/"))
                    if target.startswith("/")
                    else posixpath.normpath(posixpath.join(posixpath.dirname(part), target))
                )
                if not target.startswith("ppt/") or target not in names:
                    raise ValueError("missing_or_unsafe_relationship")
                key = rel.get("Id")
                if not key or key in result:
                    raise ValueError("duplicate_relationship")
                result[key] = (target, rel.get("Type", ""))
            return result

        def append_metadata(locator, fields):
            annotation = {"kind": fields[0][1], "locator": locator}
            annotation.update(dict(fields[1:]))
            annotations.append(annotation)
            metadata_segments.append({
                "locator": locator,
                "text": "\n".join(f"{key}: {value}" for key, value in fields),
            })

        def extract_part(part, prefix):
            root = xml(part)
            shapes = (node for node in root.iter() if node.tag in {p + "sp", p + "graphicFrame"})
            for shape_index, shape in enumerate(shapes, 1):
                placeholder = shape.find(".//" + p + "ph")
                role = placeholder.get("type") if placeholder is not None else None
                for paragraph_index, paragraph in enumerate(shape.iter(a + "p"), 1):
                    text = "".join(
                        (node.text or "") if node.tag == a + "t" else "\n"
                        for node in paragraph.iter() if node.tag in {a + "t", a + "br"}
                    )
                    if text:
                        locator = f"{prefix}/shape:{shape_index}/paragraph:{paragraph_index}"
                        segments.append({"locator": locator, "text": text})
                        fonts, bold = set(), set()
                        properties = (
                            node for node in paragraph.iter()
                            if node.tag in {a + "rPr", a + "defRPr", a + "endParaRPr"}
                        )
                        for properties_node in properties:
                            for family in ("latin", "ea", "cs"):
                                font = properties_node.find(a + family)
                                if font is not None and font.get("typeface"):
                                    fonts.add(font.get("typeface"))
                            if properties_node.get("b") is not None:
                                bold.add(properties_node.get("b") in {"1", "true", "on"})
                        if fonts or bold or role:
                            fields = [("kind", "presentation_formatting")]
                            if role:
                                fields.append(("role", role))
                            if fonts:
                                fields.append(("fonts", ", ".join(sorted(fonts))))
                            if bold:
                                fields.append((
                                    "bold",
                                    "mixed" if len(bold) > 1 else str(next(iter(bold))).lower(),
                                ))
                            append_metadata(locator + "/formatting", fields)
                        if len(segments) > 10000:
                            raise ValueError("segment_limit")
            if prefix.startswith("slide:") and "/notes" not in prefix:
                transition = next(root.iter(p + "transition"), None)
                if transition is not None:
                    effect = next(
                        (child.tag.rsplit("}", 1)[-1] for child in transition if child.tag.startswith(p)),
                        "unspecified",
                    )
                    fields = [("kind", "slide_transition"), ("effect", effect)]
                    fields.append(("slide", int(prefix.split(":", 1)[1])))
                    if transition.get("spd"):
                        fields.append(("speed", transition.get("spd")))
                    append_metadata(prefix + "/transition", fields)

        part = "ppt/presentation.xml"
        root = xml(part)
        if root.tag != p + "presentation":
            raise ValueError("invalid_presentation")
        rels = relationships(part)
        slides = root.findall(p + "sldIdLst/" + p + "sldId")
        if len(slides) > 500:
            raise ValueError("slide_limit")
        for index, slide in enumerate(slides, 1):
            target, kind = rels[slide.get(r + "id")]
            if not kind.endswith("/slide"):
                raise ValueError("invalid_slide_relationship")
            extract_part(target, f"slide:{index}")
            for notes, kind in relationships(target).values():
                if kind.endswith("/notesSlide"):
                    extract_part(notes, f"slide:{index}/notes")
        font_counts, bold_counts, title_bold_counts, transitions = {}, {}, {}, {}
        for annotation in annotations:
            if annotation["kind"] == "presentation_formatting":
                for font in annotation.get("fonts", "").split(", "):
                    if font:
                        font_counts[font] = font_counts.get(font, 0) + 1
                if "bold" in annotation:
                    value = annotation["bold"]
                    bold_counts[value] = bold_counts.get(value, 0) + 1
                    if annotation.get("role") in {"title", "ctrTitle"}:
                        title_bold_counts[value] = title_bold_counts.get(value, 0) + 1
            elif annotation["kind"] == "slide_transition":
                transitions.setdefault(annotation["effect"], []).append(annotation["slide"])
        summary_fields = [("kind", "presentation_summary"), ("slide_count", len(slides))]
        if font_counts:
            summary_fields.append(("observed_fonts", "; ".join(
                f"{font} ({count} paragraphs)" for font, count in sorted(font_counts.items())
            )))
        if bold_counts:
            summary_fields.append(("explicit_bold", "; ".join(
                f"{value} ({count} paragraphs)" for value, count in sorted(bold_counts.items())
            )))
        if title_bold_counts:
            summary_fields.append(("title_placeholder_bold", "; ".join(
                f"{value} ({count} paragraphs)" for value, count in sorted(title_bold_counts.items())
            )))
        if transitions:
            summary_fields.append(("slide_transitions", "; ".join(
                f"{effect} on slides {','.join(map(str, slide_numbers))}"
                for effect, slide_numbers in sorted(transitions.items())
            )))
        append_metadata("presentation:summary", summary_fields)
        if len(segments) + len(metadata_segments) > 10000:
            raise ValueError("segment_limit")
        segments = [metadata_segments[-1], *segments, *metadata_segments[:-1]]
    return segments, annotations, warnings


def _xlsx_cell(cell, shared, x):
    reference = cell.get("r") or ""
    kind = cell.get("t", "n")
    value = cell.find(x + "v")
    if kind == "inlineStr":
        inline = cell.find(x + "is")
        text = (
            "".join(node.text or "" for node in inline.iter(x + "t"))
            if inline is not None
            else ""
        )
    elif kind == "s":
        index = int(value.text) if value is not None and value.text is not None else -1
        text = shared[index] if 0 <= index < len(shared) else ""
    elif kind == "b":
        text = "TRUE" if value is not None and value.text == "1" else "FALSE"
    else:
        text = value.text if value is not None and value.text is not None else ""
    if not text:
        return ""
    return f"{reference}={text}" if reference else text


def _xlsx_sheet(archive, name, title, shared, x, segments):
    rows = _xml(archive, name).findall(x + "sheetData/" + x + "row")
    if len(rows) > 100000:
        raise ValueError("row_limit")
    for row in rows:
        number = row.get("r") or str(len(segments) + 1)
        cells = (_xlsx_cell(cell, shared, x) for cell in row.findall(x + "c"))
        text = "\t".join(item for item in cells if item)
        if text:
            segments.append({"locator": f"sheet:{title}!row:{number}", "text": text})


def xlsx(data):
    """Cell values via workbook relationships; formulas are never recalculated."""
    x = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    package_r = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    segments, warnings = [], [
        "Cell values and text only; formulas are shown as their stored results, never "
        "recalculated. Formatting, charts, drawings, comments, pivot tables and external "
        "links are not evaluated."
    ]
    archive, names = _package(data)
    with archive:
        if "xl/workbook.xml" not in names:
            raise ValueError("invalid_xlsx")
        shared = []
        if "xl/sharedStrings.xml" in names:
            for item in _xml(archive, "xl/sharedStrings.xml").findall(x + "si"):
                if len(shared) >= 200000:
                    raise ValueError("shared_string_limit")
                shared.append("".join(node.text or "" for node in item.iter(x + "t")))
        relationships = {}
        if "xl/_rels/workbook.xml.rels" in names:
            for rel in _xml(archive, "xl/_rels/workbook.xml.rels").findall(
                package_r + "Relationship"
            ):
                if rel.get("TargetMode") == "External":
                    warnings.append("workbook: external relationship ignored")
                    continue
                target = rel.get("Target", "")
                if not target or target.startswith("/") or "\\" in target or ":" in target:
                    raise ValueError("unsafe_relationship")
                target = posixpath.normpath(posixpath.join("xl", target))
                if not target.startswith("xl/") or target not in names:
                    raise ValueError("missing_or_unsafe_relationship")
                key = rel.get("Id")
                if not key or key in relationships:
                    raise ValueError("duplicate_relationship")
                relationships[key] = (target, rel.get("Type", ""))
        sheets = _xml(archive, "xl/workbook.xml").findall(x + "sheets/" + x + "sheet")
        if len(sheets) > 100:
            raise ValueError("sheet_limit")
        for sheet in sheets:
            target, kind = relationships.get(sheet.get(r + "id"), (None, ""))
            if target is None or not kind.endswith("/worksheet"):
                raise ValueError("invalid_sheet_relationship")
            _xlsx_sheet(archive, target, sheet.get("name") or target, shared, x, segments)
            if len(segments) > 10000:
                raise ValueError("segment_limit")
    return segments, [], warnings


CALENDAR_FIELDS = (
    "UID",
    "SUMMARY",
    "DTSTART",
    "DTEND",
    "DURATION",
    "RECURRENCE-ID",
    "RRULE",
    "LOCATION",
    "ORGANIZER",
    "ATTENDEE",
    "STATUS",
    "CATEGORIES",
    "URL",
    "DESCRIPTION",
)


def _calendar_value(item):
    to_ical = getattr(item, "to_ical", None)
    if callable(to_ical):
        try:
            return to_ical().decode("utf-8", errors="replace")
        except (ValueError, AttributeError):
            pass
    return str(item)


def _utc_offset_text(item):
    """Serialize a TZOFFSETFROM/TO value as +HHMM[SS] without a timezone database."""
    delta = getattr(item, "td", None)
    if delta is None:
        return str(item).strip() if item is not None else None
    seconds = int(delta.total_seconds())
    sign = "-" if seconds < 0 else "+"
    hours, rest = divmod(abs(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{sign}{hours:02d}{minutes:02d}" + (f"{seconds:02d}" if seconds else "")


def _calendar_time_context(value):
    values = value if isinstance(value, list) else [value] if value is not None else []
    result = []
    for item in values:
        params = getattr(item, "params", {})
        tzid = params.get("TZID")
        for raw in _calendar_value(item).split(","):
            date_only = str(params.get("VALUE", "")).upper() == "DATE" or (len(raw) == 8 and raw.isdigit())
            result.append({"value": raw, "kind": "date" if date_only else "utc" if raw.endswith("Z") else "zoned" if tzid else "floating",
                           "tzid": str(tzid) if tzid else None})
    return result


def _calendar_moment(value):
    """Normalize an ICS date/date-time to ISO-8601 without a timezone database.

    The serialized value is used so the parser never touches the timezone files
    (seccomp denies those opens after startup). TZID/offset forms are left to the
    application boundary. The separate calendar_times context must accompany
    local values; a naive serialized timestamp never establishes UTC.
    """
    if value is None:
        return None
    text = _calendar_value(value)
    if not isinstance(text, str):
        return None
    text = text.strip()
    suffix = "+00:00" if text.endswith("Z") else ""
    body = text[:-1] if suffix else text
    if len(body) == 15 and body[8] == "T" and body[:8].isdigit() and body[9:].isdigit():
        return (
            f"{body[:4]}-{body[4:6]}-{body[6:8]}"
            f"T{body[9:11]}:{body[11:13]}:{body[13:15]}{suffix}"
        )
    if len(body) == 8 and body.isdigit():
        return f"{body[:4]}-{body[4:6]}-{body[6:8]}"
    return None


def _email_address(raw):
    """Extract a bare email address from a serialized calendar participant value."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.lower().startswith("mailto:"):
        text = text[len("mailto:"):]
    text = text.split(";", 1)[0].strip()
    if "@" not in text or " " in text:
        return None
    return text.lower()


def ics(data):
    """Render calendar fields and retain bounded recurrence metadata."""
    if b"\x00" in data:
        raise ValueError("binary_calendar")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    calendar = icalendar.Calendar.from_ical(text)
    segments, annotations, warnings = [], [], [
        "Calendar fields and explicit time context only; supported IANA zones and "
        "bounded DAILY/WEEKLY recurrence are resolved later by the application. "
        "VTIMEZONE observances are retained as data for the application; "
        "alarms, attachments and embedded objects are not evaluated."
    ]
    has_vtimezone = any(item.name == "VTIMEZONE" for item in calendar.walk())
    for zone in calendar.walk("VTIMEZONE"):
        observances = []
        for part in zone.subcomponents:
            if part.name not in {"STANDARD", "DAYLIGHT"}:
                continue
            rdates = part.get("RDATE")
            rdates = rdates if isinstance(rdates, list) else [rdates] if rdates is not None else []
            observances.append({
                "type": part.name,
                "dtstart": _calendar_value(part.get("DTSTART")) if part.get("DTSTART") is not None else None,
                "offset_from": _utc_offset_text(part.get("TZOFFSETFROM")),
                "offset_to": _utc_offset_text(part.get("TZOFFSETTO")),
                "rrule": _calendar_value(part.get("RRULE")) if part.get("RRULE") is not None else None,
                "rdate": [value for item in rdates for value in _calendar_value(item).split(",") if value],
            })
        tzid = zone.get("TZID")
        annotations.append({"kind": "calendar_timezone", "tzid": str(tzid) if tzid is not None else None,
                            "observances": observances[:64]})
    count = 0
    for component in calendar.walk():
        if component.name not in {"VEVENT", "VTODO", "VJOURNAL"}:
            continue
        count += 1
        if count > 5000:
            raise ValueError("component_limit")
        lines = []
        for field in CALENDAR_FIELDS:
            value = component.get(field)
            if value is None:
                continue
            values = value if isinstance(value, list) else [value]
            for item in values:
                params = getattr(item, "params", {})
                context = "".join(f";{key}={params[key]}" for key in ("TZID", "VALUE", "RANGE") if key in params)
                lines.append(f"{field}{context}: {_calendar_value(item)}")
        if not lines:
            continue
        uid = component.get("UID")
        locator = f"calendar:{component.name}:{uid if uid is not None else count}"
        recurrence_id = _calendar_moment(component.get("RECURRENCE-ID"))
        if recurrence_id:
            locator += f"/recurrence:{recurrence_id}"
        segments.append({"locator": locator, "text": "\n".join(lines)})
        summary = component.get("SUMMARY")
        location = component.get("LOCATION")
        annotations.append(
            {
                "kind": "calendar_event",
                "component": component.name,
                "locator": locator,
                "uid": str(uid) if uid is not None else None,
                "summary": str(summary) if summary is not None else None,
                "location": str(location) if location is not None else None,
                "start": _calendar_moment(component.get("DTSTART")),
                "end": _calendar_moment(component.get("DTEND")),
                "calendar_times": {
                    "start": _calendar_time_context(component.get("DTSTART")),
                    "end": _calendar_time_context(component.get("DTEND") or component.get("DUE")),
                    "recurrence_id": _calendar_time_context(component.get("RECURRENCE-ID")),
                    "rdate": _calendar_time_context(component.get("RDATE")),
                    "exdate": _calendar_time_context(component.get("EXDATE")),
                },
                "calendar_has_vtimezone": has_vtimezone,
                "status": str(component.get("STATUS") or "").upper() or None,
                "recurrence_id": recurrence_id,
                "recurrence_range": str(getattr(component.get("RECURRENCE-ID"), "params", {}).get("RANGE", "")) or None,
                "recurring": component.get("RRULE") is not None,
                "rrule": _calendar_value(component.get("RRULE")) if component.get("RRULE") is not None else None,
                "rdate": _calendar_value(component.get("RDATE")) if component.get("RDATE") is not None else None,
                "exdate": _calendar_value(component.get("EXDATE")) if component.get("EXDATE") is not None else None,
            }
        )
        for field in ("ORGANIZER", "ATTENDEE"):
            value = component.get(field)
            if value is None:
                continue
            values = value if isinstance(value, list) else [value]
            for item in values:
                address = _email_address(_calendar_value(item))
                if address is not None:
                    annotations.append({
                        "kind": "entity", "entity_kind": "email",
                        "address": address,
                        "display": str(getattr(item, "params", {}).get("CN") or "").strip() or None,
                        "locator": locator, "role": field.casefold(),
                    })
    if not segments:
        warnings.append("No VEVENT, VTODO or VJOURNAL components were found.")
    return segments, annotations, warnings


# ---------------------------------------------------------------------------
# Video container probe (MP4/MOV ISO-BMFF and WebM/Matroska EBML).
#
# Deterministic and dependency-free: reads only container structure (duration,
# track list, codecs, dimensions, rotation, languages). It never decodes frames,
# keyframes, audio or subtitle sample payloads, and it reads no source path.
# ---------------------------------------------------------------------------

_MP4_CONTAINER = {"mp4": "mp4", "m4v": "mp4", "mov": "mov"}
_WEBM_CONTAINER = {"webm": "webm", "mkv": "matroska"}
_MP4_HANDLERS = {
    "vide": "video",
    "soun": "audio",
    "subt": "subtitle",
    "sbtl": "subtitle",
    "text": "subtitle",
    "clcp": "subtitle",
    "meta": "metadata",
}
_WEBM_TRACK_TYPES = {1: "video", 2: "audio", 17: "subtitle"}


def _u16(data, offset):
    return int.from_bytes(data[offset : offset + 2], "big")


def _u32(data, offset):
    return int.from_bytes(data[offset : offset + 4], "big")


def _u64(data, offset):
    return int.from_bytes(data[offset : offset + 8], "big")


def _fixed16(value):
    if value & 0x80000000:
        value -= 0x100000000
    return value / 65536.0


def _rotation_degrees(matrix):
    a, b = _fixed16(matrix[0]), _fixed16(matrix[1])
    if a == 0 and b == 0:
        return 0
    angle = math.degrees(math.atan2(b, a))
    for candidate in (0, 90, 180, 270, -90, -180, -270):
        if abs(angle - candidate) < 1:
            return candidate % 360
    return int(round(angle)) % 360


def _mp4_boxes(data, start, end):
    offset = start
    while offset + 8 <= end:
        size = _u32(data, offset)
        box_type = bytes(data[offset + 4 : offset + 8])
        header = 8
        if size == 1:
            if offset + 16 > end:
                raise ValueError("invalid_video")
            size = _u64(data, offset + 8)
            header = 16
        elif size == 0:
            size = end - offset
        if size < header or offset + size > end:
            raise ValueError("invalid_video")
        yield box_type, offset + header, offset + size
        offset += size


def _mp4_find(data, start, end, name):
    for box_type, box_start, box_end in _mp4_boxes(data, start, end):
        if box_type == name:
            return box_start, box_end
    return None


def _mp4_mvhd(data, start, end):
    if end - start < 16:
        raise ValueError("invalid_video")
    version = data[start]
    if version == 1:
        timescale = _u32(data, start + 20)
        duration = _u64(data, start + 24)
    else:
        timescale = _u32(data, start + 12)
        duration = _u32(data, start + 16)
    if timescale <= 0:
        return None
    return duration / timescale


def _mp4_language(value):
    if value == 0 or value == 0x7FFF:
        return None
    letters = [((value >> 10) & 0x1F), ((value >> 5) & 0x1F), (value & 0x1F)]
    if all(1 <= letter <= 26 for letter in letters):
        return "".join(chr(letter + 0x60) for letter in letters)
    return None


def _mp4_mdhd(data, start, end):
    if end - start < 16:
        return None, None
    version = data[start]
    if version == 1:
        timescale = _u32(data, start + 20)
        duration = _u64(data, start + 24)
        language = _mp4_language(_u16(data, start + 32)) if end - start >= 34 else None
    else:
        timescale = _u32(data, start + 12)
        duration = _u32(data, start + 16)
        language = _mp4_language(_u16(data, start + 20)) if end - start >= 22 else None
    return language, (duration / timescale if timescale > 0 else None)


def _mp4_stsd_codec(data, start, end):
    if end - start < 16:
        return None
    count = _u32(data, start + 4)
    if count < 1:
        return None
    return bytes(data[start + 12 : start + 16]).decode("latin-1")


def _mp4_trak(data, start, end):
    tkhd = _mp4_find(data, start, end, b"tkhd")
    mdia = _mp4_find(data, start, end, b"mdia")
    if mdia is None:
        return None
    handler = "other"
    hdlr = _mp4_find(data, mdia[0], mdia[1], b"hdlr")
    if hdlr is not None and hdlr[1] - hdlr[0] >= 12:
        raw = bytes(data[hdlr[0] + 8 : hdlr[0] + 12]).decode("latin-1")
        handler = _MP4_HANDLERS.get(raw, "other")
    language, media_duration = _mp4_mdhd_at(data, mdia)
    codec = None
    minf = _mp4_find(data, mdia[0], mdia[1], b"minf")
    if minf is not None:
        stbl = _mp4_find(data, minf[0], minf[1], b"stbl")
        if stbl is not None:
            stsd = _mp4_find(data, stbl[0], stbl[1], b"stsd")
            if stsd is not None:
                codec = _mp4_stsd_codec(data, stsd[0], stsd[1])
    width = height = rotation = None
    if tkhd is not None:
        width, height, rotation = _mp4_tkhd_geometry(data, tkhd[0], tkhd[1])
    return {
        "type": handler,
        "codec": codec,
        "language": language,
        "width": width,
        "height": height,
        "rotation": rotation,
        "duration_seconds": media_duration,
    }


def _mp4_mdhd_at(data, mdia):
    mdhd = _mp4_find(data, mdia[0], mdia[1], b"mdhd")
    if mdhd is None:
        return None, None
    return _mp4_mdhd(data, mdhd[0], mdhd[1])


def _mp4_tkhd_geometry(data, start, end):
    if end - start < 8:
        return None, None, None
    version = data[start]
    base = start + (52 if version == 1 else 40)
    matrix_end = base + 36
    if matrix_end + 8 > end:
        return None, None, None
    matrix = [_u32(data, base + 4 * index) for index in range(9)]
    rotation = _rotation_degrees(matrix)
    width = _u32(data, matrix_end) >> 16
    height = _u32(data, matrix_end + 4) >> 16
    return width or None, height or None, rotation


def mp4_probe(data, container):
    moov = _mp4_find(data, 0, len(data), b"moov")
    if moov is None:
        warnings = [
            "MP4 movie metadata (moov) was not found in the probed range; "
            "the file may be fragmented or truncated."
        ]
        return [], [], warnings
    duration = None
    mvhd = _mp4_find(data, moov[0], moov[1], b"mvhd")
    if mvhd is not None:
        duration = _mp4_mvhd(data, mvhd[0], mvhd[1])
    tracks = []
    for box_type, box_start, box_end in _mp4_boxes(data, moov[0], moov[1]):
        if box_type == b"trak":
            track = _mp4_trak(data, box_start, box_end)
            if track is not None:
                tracks.append(track)
    warnings = [
        "Video container probe does not decode frames or interpret visual content."
    ]
    return _video_segments(duration, container, tracks), tracks, warnings


# EBML element IDs (raw bytes including the marker bit), matched verbatim.
_EBML = b"\x1a\x45\xdf\xa3"
_EBML_SEGMENT = b"\x18\x53\x80\x67"
_EBML_INFO = b"\x15\x49\xa9\x66"
_EBML_TIMECODE_SCALE = b"\x2a\xd7\xb1"
_EBML_DURATION = b"\x44\x89"
_EBML_TRACKS = b"\x16\x54\xae\x6b"
_EBML_TRACK_ENTRY = b"\xae"
_EBML_TRACK_TYPE = b"\x83"
_EBML_CODEC_ID = b"\x86"
_EBML_LANGUAGE = b"\x22\xb5\x9c"
_EBML_VIDEO = b"\xe0"
_EBML_PIXEL_WIDTH = b"\xb0"
_EBML_PIXEL_HEIGHT = b"\xba"
_EBML_AUDIO = b"\xe1"
_EBML_SAMPLING_FREQUENCY = b"\xb5"
_EBML_CHANNELS = b"\x9f"


def _ebml_id(data, offset):
    first = data[offset]
    if first == 0:
        raise ValueError("invalid_video")
    length = 1
    mask = 0x80
    while not first & mask:
        mask >>= 1
        length += 1
        if length > 4:
            raise ValueError("invalid_video")
    if offset + length > len(data):
        raise ValueError("invalid_video")
    return bytes(data[offset : offset + length]), length


def _ebml_size(data, offset):
    first = data[offset]
    if first == 0:
        raise ValueError("invalid_video")
    length = 1
    mask = 0x80
    while not first & mask:
        mask >>= 1
        length += 1
        if length > 8:
            raise ValueError("invalid_video")
    if offset + length > len(data):
        raise ValueError("invalid_video")
    value = first & (mask - 1)
    for index in range(1, length):
        value = (value << 8) | data[offset + index]
    if value == (1 << (7 * length)) - 1:
        return None, length
    return value, length


def _ebml_elements(data, start, end, depth=0):
    if depth > 16:
        raise ValueError("invalid_video")
    offset = start
    while offset < end:
        element_id, id_length = _ebml_id(data, offset)
        size, size_length = _ebml_size(data, offset + id_length)
        body = offset + id_length + size_length
        if size is None:
            size = end - body
        if body + size > end or size < 0:
            raise ValueError("invalid_video")
        yield element_id, body, body + size
        offset = body + size


def _ebml_uint(data, start, end):
    return int.from_bytes(data[start:end], "big")


def _ebml_float(data, start, end):
    if end - start == 4:
        return struct.unpack(">f", data[start:end])[0]
    if end - start == 8:
        return struct.unpack(">d", data[start:end])[0]
    return float(_ebml_uint(data, start, end))


def _ebml_text(data, start, end):
    return bytes(data[start:end]).decode("utf-8", errors="replace").strip()


def _webm_track(data, start, end):
    track = {"type": "other", "codec": None, "language": None}
    for element_id, body, body_end in _ebml_elements(data, start, end):
        if element_id == _EBML_TRACK_TYPE:
            track["type"] = _WEBM_TRACK_TYPES.get(
                _ebml_uint(data, body, body_end), "other"
            )
        elif element_id == _EBML_CODEC_ID:
            track["codec"] = _ebml_text(data, body, body_end)
        elif element_id == _EBML_LANGUAGE:
            track["language"] = _ebml_text(data, body, body_end) or None
        elif element_id == _EBML_VIDEO:
            for child_id, child, child_end in _ebml_elements(data, body, body_end):
                if child_id == _EBML_PIXEL_WIDTH:
                    track["width"] = _ebml_uint(data, child, child_end) or None
                elif child_id == _EBML_PIXEL_HEIGHT:
                    track["height"] = _ebml_uint(data, child, child_end) or None
        elif element_id == _EBML_AUDIO:
            for child_id, child, child_end in _ebml_elements(data, body, body_end):
                if child_id == _EBML_SAMPLING_FREQUENCY:
                    track["sample_rate"] = _ebml_float(data, child, child_end) or None
                elif child_id == _EBML_CHANNELS:
                    track["channels"] = _ebml_uint(data, child, child_end) or None
    return track


def webm_probe(data, container):
    duration = None
    timecode_scale = 1_000_000
    tracks = []
    for element_id, body, body_end in _ebml_elements(data, 0, len(data)):
        if element_id != _EBML_SEGMENT:
            continue
        for child_id, child, child_end in _ebml_elements(data, body, body_end):
            if child_id == _EBML_INFO:
                for info_id, info, info_end in _ebml_elements(data, child, child_end):
                    if info_id == _EBML_TIMECODE_SCALE:
                        timecode_scale = _ebml_uint(data, info, info_end) or timecode_scale
                    elif info_id == _EBML_DURATION:
                        duration = _ebml_float(data, info, info_end)
            elif child_id == _EBML_TRACKS:
                for track_id, track, track_end in _ebml_elements(
                    data, child, child_end
                ):
                    if track_id == _EBML_TRACK_ENTRY:
                        tracks.append(_webm_track(data, track, track_end))
    if duration is not None:
        duration = duration * timecode_scale / 1_000_000_000
    warnings = [
        "Video container probe does not decode frames or interpret visual content."
    ]
    return _video_segments(duration, container, tracks), tracks, warnings


def _video_segments(duration, container, tracks):
    counts = {"video": 0, "audio": 0, "subtitle": 0}
    for track in tracks:
        if track["type"] in counts:
            counts[track["type"]] += 1
    lines = [
        f"container: {container}",
        (
            f"duration_seconds: {duration:.3f}"
            if isinstance(duration, (int, float)) and duration > 0
            else "duration_seconds: unknown"
        ),
        (
            f"tracks: {len(tracks)} "
            f"(video {counts['video']}, audio {counts['audio']}, "
            f"subtitle {counts['subtitle']})"
        ),
    ]
    segments = [{"locator": "video", "text": "\n".join(lines)}]
    for index, track in enumerate(tracks, 1):
        parts = [f"type: {track['type']}"]
        if track.get("codec"):
            parts.append(f"codec: {track['codec']}")
        if track.get("language"):
            parts.append(f"language: {track['language']}")
        if track.get("width") and track.get("height"):
            parts.append(f"dimensions: {track['width']}x{track['height']}")
        if track.get("rotation"):
            parts.append(f"rotation_degrees: {track['rotation']}")
        if track.get("channels"):
            parts.append(f"channels: {track['channels']}")
        if track.get("sample_rate"):
            parts.append(f"sample_rate_hz: {int(track['sample_rate'])}")
        segments.append({"locator": f"video:track:{index}", "text": "\n".join(parts)})
    return segments


def video(data, kind):
    """Probe an MP4/MOV or WebM/Matroska container without decoding media."""
    if not data:
        raise ValueError("empty_video")
    if data[:4] == b"\x1a\x45\xdf\xa3":
        container = _WEBM_CONTAINER.get(kind, "matroska")
        segments, tracks, warnings = webm_probe(data, container)
    elif len(data) >= 12 and data[4:8] == b"ftyp":
        container = _MP4_CONTAINER.get(kind, "mp4")
        segments, tracks, warnings = mp4_probe(data, container)
    else:
        raise ValueError("invalid_video")
    if not segments:
        raise ValueError("invalid_video")
    annotations = [{"kind": "video_probe", "container": container, "tracks": tracks}]
    return segments, annotations, warnings


# Notebooks are JSON; only cell sources/known text outputs are read as text.
NOTEBOOK_CELLS = 5000
NOTEBOOK_TEXT_BYTES = 1_000_000
# Checkpoints are zip-or-pickle; only the zip table of contents is listed.
CHECKPOINT_ENTRIES = 2000
CHECKPOINT_TOTAL_BYTES = 20 * 1024 * 1024


def _notebook_str(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(item for item in value if isinstance(item, str))
    return ""


def ipynb(data):
    """Project Jupyter notebook cells to text. No code execution or rendering."""
    payload = json.loads(data.decode("utf-8", "replace"))
    cells = payload.get("cells") if isinstance(payload, dict) else None
    if not isinstance(cells, list):
        raise ValueError("invalid_notebook")
    segments = []
    total = 0
    for index, cell in enumerate(cells, 1):
        if index > NOTEBOOK_CELLS:
            break
        if not isinstance(cell, dict):
            continue
        cell_type = cell.get("cell_type") or "unknown"
        lines = [f"cell_type: {cell_type}", _notebook_str(cell.get("source")).strip()]
        for output in cell.get("outputs") or []:
            if not isinstance(output, dict):
                continue
            text = _notebook_str(output.get("text"))
            if not text and isinstance(output.get("data"), dict):
                text = _notebook_str(output["data"].get("text/plain"))
            if text.strip():
                lines.append("output:\n" + text.strip())
        body = "\n".join(line for line in lines if line)
        total += len(body)
        if total > NOTEBOOK_TEXT_BYTES:
            break
        segments.append({"locator": f"cell:{index}", "text": body})
    if not segments:
        segments.append({"locator": "notebook", "text": "Notebook contains no cells."})
    warnings = [
        "Notebook cells were read as text; rich outputs (images, HTML, widgets) "
        "are not rendered and no code was executed."
    ]
    return segments, [], warnings


def checkpoint(data):
    """List a model checkpoint's zip table of contents; never deserialize it."""
    if not data:
        raise ValueError("empty_checkpoint")
    warnings = [
        "Model checkpoint treated as opaque data; it was not deserialized. "
        "Unpickling a checkpoint can execute arbitrary code."
    ]
    if data[:2] != b"PK":
        body = (
            "container: opaque\n"
            "note: not a ZIP container; a pickle-based checkpoint is not loaded "
            "(deserialization can execute code). No tensor values were read."
        )
        return [{"locator": "checkpoint", "text": body}], [], warnings
    archive = zipfile.ZipFile(io.BytesIO(data))
    entries = archive.infolist()
    lines = ["container: zip", f"entries: {len(entries)}"]
    total = 0
    for item in entries[:CHECKPOINT_ENTRIES]:
        if (
            item.filename.startswith("/")
            or ".." in item.filename.split("/")
            or "\\" in item.filename
        ):
            raise ValueError("unsafe_archive")
        total += item.file_size
        if total > CHECKPOINT_TOTAL_BYTES:
            break
        lines.append(f"entry: {item.filename} ({item.file_size} bytes)")
    warnings.append("Checkpoint weights, tensors and code were not read or executed.")
    return [{"locator": "checkpoint", "text": "\n".join(lines)}], [], warnings


# Both checkpoint suffixes share one handler; the worker dispatches by kind.
pt = checkpoint
pth = checkpoint
