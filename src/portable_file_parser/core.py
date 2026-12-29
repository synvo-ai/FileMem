from __future__ import annotations

import dataclasses
import re
import zipfile
import tempfile
from urllib.parse import quote
from dataclasses import dataclass, field
from pathlib import Path

from portable_file_parser.formats import basic
from portable_file_parser.formats import media
from portable_file_parser.formats import office
from portable_file_parser.formats import structured
from portable_file_parser.views.llm import build_llm_view
from portable_file_parser.location import DEFAULT_LOCATION_METADATA_FILES, lookup_location
from portable_file_parser.models import Limits, ParseResult
from portable_file_parser.views.natural import render_content
from portable_file_parser.utils import MODALITIES, birth_time, iso_timestamp, mime_for, safe_name


SUPPORTED = {
    "bin", "csv", "docx", "eml", "gif", "ics", "ipynb", "jpeg", "jpg", "json",
    "log", "md", "mkv", "mp3", "mp4", "npy", "npz", "pdf", "pkl", "png", "pptx",
    "pt", "pth", "py", "sqlite", "txt", "wav", "xlsx",
}


@dataclass
class ParseOptions:
    limits: Limits = field(default_factory=Limits)
    verbose: bool = False
    attachment_cache_dir: Path = Path("~/.cache/filemem/parser")
    derive_dir: Path | None = None
    extract_attachments: bool = False
    convert_gif: bool = False
    convert_video: bool = False
    extract_audio: bool = False
    render_office: bool = False
    render_pdf_pages: bool = False
    creation_date: str | None = None
    modification_date: str | None = None
    latitude: float | None = None
    longtitude: float | None = None
    location: str | None = None
    location_metadata_files: tuple[str | Path, ...] = DEFAULT_LOCATION_METADATA_FILES
    parse_email_attachments: bool = True


def _detection(kind: str, method: str, evidence: str, confidence: str, header: bytes) -> dict:
    return {
        "detected_type": kind,
        "method": method,
        "evidence": evidence,
        "confidence": confidence,
        "header_hex": header[:32].hex(),
    }


def detect_type_details(path: Path, max_magic_bytes: int = 4096, max_archive_members: int = 10_000) -> dict:
    with path.open("rb") as stream:
        header = stream.read(max_magic_bytes)
    suffix = path.suffix.lower().lstrip(".")
    if header.startswith(b"%PDF-"):
        return _detection("pdf", "magic_number", "%PDF-", "high", header)
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return _detection("png", "magic_number", "PNG signature", "high", header)
    if header.startswith(b"\xff\xd8\xff"):
        return _detection("jpeg", "magic_number", "JPEG SOI marker", "high", header)
    if header.startswith((b"GIF87a", b"GIF89a")):
        return _detection("gif", "magic_number", header[:6].decode("ascii"), "high", header)
    if header.startswith(b"\x93NUMPY"):
        return _detection("npy", "magic_number", "NumPy NPY signature", "high", header)
    if header.startswith(b"SQLite format 3\x00"):
        return _detection("sqlite", "magic_number", "SQLite format 3", "high", header)
    if header.startswith(b"ID3") or header[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return _detection("mp3", "magic_number", "ID3 or MPEG audio frame sync", "high", header)
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return _detection("wav", "magic_number", "RIFF WAVE signature", "high", header)
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12].decode("latin-1", errors="replace")
        return _detection("mp4", "magic_number", f"ISO-BMFF ftyp brand {brand}", "high", header)
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return _detection("mkv", "magic_number", "EBML signature", "high", header)
    if len(header) >= 2 and header[0] == 0x80 and header[1] <= 5:
        kind = suffix if suffix in {"pt", "pth"} else "pkl"
        return _detection(kind, "magic_number", f"pickle protocol {header[1]}", "high", header)
    if header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        try:
            with zipfile.ZipFile(path) as archive:
                members = archive.infolist()
                if len(members) > max_archive_members:
                    return _detection("bin", "zip_members", "ZIP member count exceeds inspection limit", "high", header)
                names = {item.filename for item in members}
            if "word/document.xml" in names:
                return _detection("docx", "zip_members", "word/document.xml", "high", header)
            if "ppt/presentation.xml" in names:
                return _detection("pptx", "zip_members", "ppt/presentation.xml", "high", header)
            if "xl/workbook.xml" in names:
                return _detection("xlsx", "zip_members", "xl/workbook.xml", "high", header)
            if any(name.endswith("data.pkl") for name in names):
                kind = suffix if suffix in {"pt", "pth"} else "pt"
                return _detection(kind, "zip_members", "PyTorch data.pkl member", "high", header)
            if any(name.lower().endswith(".npy") for name in names):
                return _detection("npz", "zip_members", "ZIP contains NPY members", "high", header)
            return _detection("bin", "magic_number", "unrecognized ZIP archive", "high", header)
        except (OSError, zipfile.BadZipFile):
            return _detection("bin", "magic_number", "invalid ZIP-like payload", "high", header)
    stripped = header.lstrip(b"\xef\xbb\xbf\x00\x09\x0a\x0d\x20")
    upper = stripped[:256].upper()
    if upper.startswith(b"BEGIN:VCALENDAR"):
        return _detection("ics", "text_signature", "BEGIN:VCALENDAR", "high", header)
    if stripped.startswith((b"{", b"[")):
        if b'"nbformat"' in header and b'"cells"' in header:
            return _detection("ipynb", "text_signature", "JSON notebook keys", "medium", header)
        return _detection("json", "text_signature", "JSON opening token", "medium", header)
    decoded = header.decode("utf-8", errors="ignore")
    mail_headers = len(re.findall(r"(?im)^(from|to|subject|date|message-id|mime-version|content-type):", decoded))
    if mail_headers >= 2:
        return _detection("eml", "text_signature", f"{mail_headers} RFC-style header fields", "medium", header)
    if suffix in SUPPORTED:
        if b"\x00" in header and not header.startswith((b"\xff\xfe", b"\xfe\xff")) and suffix in {"csv", "json", "log", "md", "py", "txt"}:
            return _detection("bin", "binary_heuristic", "NUL byte in a declared text format", "medium", header)
        return _detection(suffix, "suffix_fallback", f"no reliable magic number for .{suffix}", "low", header)
    return _detection("bin", "binary_fallback", "no recognized signature", "low", header)


def _present_content(kind: str, content: dict, options: ParseOptions) -> str | list[dict] | dict:
    if not options.verbose:
        return render_content(kind, content)
    llm = build_llm_view(kind, content, options.limits)
    return {**content, "llm": llm}


def parse_file(file_path: str | Path, options: ParseOptions | None = None, *, _depth: int = 0, _budget: dict | None = None, _source: str | None = None) -> dict:
    from portable_file_parser.utils import relative_path
    path = Path(relative_path(file_path))
    if not path.is_file():
        raise FileNotFoundError(path)
    options = options or ParseOptions()
    budget = _budget if _budget is not None else {"bytes": 0, "count": 0}
    stat = path.stat()
    size = stat.st_size
    suffix_type = path.suffix.lower().lstrip(".") or "bin"
    detection = detect_type_details(path, options.limits.max_magic_bytes, options.limits.max_archive_members)
    detected = detection["detected_type"]
    location_record, location_warnings = lookup_location(
        path,
        options.location_metadata_files,
        options.limits.max_rows,
    )
    result = ParseResult(
        name=path.name,
        path=str(path),
        type=suffix_type,
        detected_type=detected,
        modality=MODALITIES.get(detected, MODALITIES.get(suffix_type, "binary")),
        size=size,
        creation_date=(
            options.creation_date
            or getattr(location_record, "creation_date", None)
            or birth_time(path)
        ),
        modification_date=(
            options.modification_date
            or getattr(location_record, "modification_date", None)
            or iso_timestamp(stat.st_mtime)
        ),
        latitude=options.latitude if options.latitude is not None else getattr(location_record, "latitude", None),
        longtitude=options.longtitude if options.longtitude is not None else getattr(location_record, "longitude", None),
        location=options.location if options.location is not None else getattr(location_record, "location", None),
        mime_type=mime_for(path),
        detection={"declared_type": suffix_type, **detection},
    )
    if result.creation_date is None:
        result.warnings.append("Creation time is unavailable on this filesystem; ctime was not mislabeled as creation time.")
    result.warnings.extend(location_warnings)
    aliases = {"jpg": "jpeg"}
    if aliases.get(detected, detected) != aliases.get(suffix_type, suffix_type) and suffix_type in SUPPORTED:
        result.warnings.append(f"Content signature indicates {detected}, while the filename suffix is {suffix_type}.")
    if size > options.limits.max_file_bytes:
        result.content = _present_content(detected, {"inspection": "metadata_only"}, options)
        result.warnings.append("File exceeds max_file_bytes; body parsing was skipped.")
        return result.to_dict()

    parser_type = detected
    if parser_type == "sqlite":
        result.parser_version += ".sqlite1"
    elif parser_type == "json":
        result.parser_version += ".structured2"
    elif parser_type == "csv":
        result.parser_version += ".structured1"
    elif parser_type == "xlsx":
        result.parser_version += ".worksheet1"
    elif parser_type == "eml":
        result.parser_version += ".mime2"
    elif parser_type == "pptx":
        result.parser_version += ".canonical2"
    elif parser_type == "pdf":
        result.parser_version += ".canonical1.rows1"
    elif parser_type in {"docx", "ipynb"}:
        result.parser_version += ".canonical1"
    if parser_type == "docx":
        result.parser_version += ".script1"
    try:
        artifacts: list[dict] = []
        warnings: list[str] = []
        if parser_type in {"docx", "pptx", "xlsx", "npz"}:
            _check_archive_expansion(path, options.limits)
        if parser_type == "bin":
            content, warnings = basic.parse_binary(path, options.limits)
        elif parser_type in ("txt", "log"):
            content, warnings = basic.parse_text(path, options.limits)
        elif parser_type == "csv":
            content, warnings = basic.parse_csv(path, options.limits)
        elif parser_type == "json":
            content, warnings = basic.parse_json(path, options.limits)
        elif parser_type == "md":
            content, warnings = basic.parse_markdown(path, options.limits)
        elif parser_type == "py":
            content, warnings = basic.parse_python(path, options.limits)
        elif parser_type == "pkl":
            content, warnings = basic.parse_pickle(path, options.limits)
        elif parser_type in ("pt", "pth"):
            content, warnings = basic.parse_checkpoint(path, options.limits)
        elif parser_type in ("npy", "npz"):
            content, warnings = basic.parse_numpy(path, options.limits, parser_type)
        elif parser_type == "sqlite":
            content, warnings = basic.parse_sqlite(path, options.limits)
        elif parser_type == "eml":
            def parse_attachment(payload, filename, metadata):
                source = f"attachment://{quote(_source or str(path), safe='')}/{metadata['index']}/{quote(filename, safe='')}"
                child_options = dataclasses.replace(
                    options, creation_date=None, modification_date=None,
                    latitude=None, longtitude=None, location=None,
                    location_metadata_files=(), derive_dir=None,
                )
                reason = None
                if not options.parse_email_attachments:
                    reason = "Attachment content not parsed by selected metadata-only policy."
                elif _depth >= options.limits.max_attachment_depth:
                    reason = "Attachment nesting depth limit reached."
                elif len(payload) > options.limits.max_attachment_bytes:
                    reason = "Attachment exceeds max_attachment_bytes."
                elif budget["count"] >= options.limits.max_attachments or budget["bytes"] + len(payload) > options.limits.max_total_attachment_bytes:
                    reason = "Shared attachment count/byte budget exhausted."
                if reason:
                    child = ParseResult(name=filename, path=source, type=Path(filename).suffix.lstrip(".") or "bin", modality="binary", size=len(payload), creation_date=None, modification_date=None).to_dict()
                    child["warnings"].append(reason)
                else:
                    budget["count"] += 1
                    budget["bytes"] += len(payload)
                    from portable_file_parser.attachments.cache import store_attachment
                    cache = store_attachment(payload, options.attachment_cache_dir)
                    with tempfile.TemporaryDirectory(prefix="portable-attachment-") as directory:
                        temporary = Path(directory) / safe_name(filename)
                        temporary.write_bytes(payload)
                        child = parse_file(temporary, child_options, _depth=_depth + 1, _budget=budget, _source=source)
                    child.update(name=filename, path=source, creation_date=None, modification_date=None)
                    child["warnings"] = [warning for warning in child["warnings"] if not warning.startswith("Creation time is unavailable")]
                child["attachment"] = {"mime_part": str(metadata["index"]), "mime_locator": metadata["locator"], "disposition": metadata["disposition"], "content_id": metadata["content_id"], "declared_mime_type": metadata["content_type"], "sha256": metadata["sha256"]}
                if reason is None:
                    child["attachment"].update(cache)
                metadata["content_parsed"] = reason is None
                return child

            content, warnings, artifacts = structured.parse_eml(
                path, options.limits, options.derive_dir if options.extract_attachments else None, parse_attachment
            )
            for item in content["attachments"]:
                child = item.pop("parsed_file")
                if item.get("extracted_path"):
                    child["artifacts"].append({"kind": "email_attachment", "path": item["extracted_path"]})
                result.attachments.append(child)
            unparsed = sum(not item.get("content_parsed") for item in content["attachments"])
            if unparsed:
                warnings.append(f"{unparsed} email attachment(s) not parsed; attachment content is metadata-only "
                                "(name/type/size/SHA-256/MIME locator) and not covered by this extraction.")
        elif parser_type == "ics":
            content, warnings = structured.parse_ics(path, options.limits)
        elif parser_type == "ipynb":
            content, warnings = structured.parse_ipynb(path, options.limits)
        elif parser_type == "docx":
            content, warnings, artifacts = office.parse_docx(path, options.limits, options.derive_dir, options.render_office)
        elif parser_type == "pptx":
            from portable_file_parser.attachments.embedded import image_handler
            content, warnings, artifacts = office.parse_pptx(path, options.limits, options.derive_dir, options.render_office, image_handler(options, budget, _depth, _source or str(path)))
            result.attachments.extend(content.pop("embedded_attachments", []))
        elif parser_type == "xlsx":
            from portable_file_parser.attachments.embedded import image_handler
            content, warnings = office.parse_xlsx(path, options.limits, image_handler(options, budget, _depth, _source or str(path)))
            result.attachments.extend(content.pop("embedded_attachments", []))
        elif parser_type in ("gif", "jpeg", "jpg", "png"):
            from portable_file_parser.attachments.embedded import image_handler
            content, warnings, artifacts, latitude, longitude = media.parse_image(
                path, options.limits, options.derive_dir, options.convert_gif,
                image_handler(options, budget, _depth, _source or str(path)) if parser_type == "gif" else None,
            )
            result.attachments.extend(content.pop("embedded_attachments", []))
            result.latitude = result.latitude if result.latitude is not None else latitude
            result.longtitude = result.longtitude if result.longtitude is not None else longitude
        elif parser_type in ("mp3", "mp4", "mkv", "wav"):
            content, warnings, artifacts = media.parse_media(
                path, options.derive_dir, options.convert_video, options.extract_audio, kind=parser_type
            )
        elif parser_type == "pdf":
            content, warnings, artifacts = media.parse_pdf(path, options.limits, options.derive_dir, options.render_pdf_pages)
        else:
            content, warnings = basic.parse_binary(path, options.limits)
        result.content = _present_content(parser_type, content, options)
        result.warnings.extend(warnings)
        result.artifacts.extend(artifacts)
        result.parser = f"portable.{parser_type}"
    except Exception as exc:
        error_content = {"error": {"type": type(exc).__name__, "message": str(exc)}}
        result.content = _present_content(parser_type, error_content, options)
        result.warnings.append("Parser failed; metadata remains available and no unsafe fallback was attempted.")
        result.parser = f"portable.{parser_type}"
    return result.to_dict()


def _check_archive_expansion(path: Path, limits: Limits) -> None:
    """Reject ZIP containers whose declared expansion is bomb-shaped before any member is read."""
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > limits.max_archive_members:
            raise ValueError("Archive member count exceeds max_archive_members.")
        if sum(member.file_size for member in members) > limits.max_archive_uncompressed_bytes:
            raise ValueError("Archive declared expansion exceeds max_archive_uncompressed_bytes.")
        for member in members:
            if (member.file_size > limits.archive_ratio_floor_bytes
                    and member.file_size > limits.max_archive_compression_ratio * max(member.compress_size, 1)):
                raise ValueError("Archive member exceeds the compression-ratio expansion limit.")
