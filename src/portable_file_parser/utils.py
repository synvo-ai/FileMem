from __future__ import annotations

import os


def relative_path(path, base=None) -> str:
    """Public filesystem paths are relative to the caller's working directory."""
    return os.path.relpath(os.path.expanduser(os.fspath(path)), base).replace(os.sep, "/")

import hashlib
import html
import mimetypes
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


MODALITIES = {
    "gif": "image", "jpeg": "image", "jpg": "image", "png": "image",
    "mkv": "video", "mp4": "video", "mp3": "audio", "wav": "audio",
    "csv": "table", "sqlite": "database", "xlsx": "spreadsheet",
    "docx": "document", "eml": "document", "ics": "calendar",
    "ipynb": "notebook", "json": "structured_data", "log": "text",
    "md": "document", "npy": "tensor", "npz": "tensor", "pdf": "document", "pkl": "binary",
    "pptx": "presentation", "pt": "tensor", "pth": "tensor", "py": "code",
    "txt": "text", "bin": "binary",
}


def iso_timestamp(value: float) -> str:
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def birth_time(path: Path) -> str | None:
    stat = path.stat()
    value = getattr(stat, "st_birthtime", None)
    if value is not None:
        return iso_timestamp(value)
    if os.name == "nt":
        return iso_timestamp(stat.st_ctime)
    return None


def mime_for(path: Path) -> str | None:
    return mimetypes.guess_type(path.name)[0]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_file(path: Path, max_full_bytes: int, sample_bytes: int) -> dict[str, Any]:
    size = path.stat().st_size
    if size <= max_full_bytes:
        return {"algorithm": "sha256", "value": sha256_file(path), "scope": "full", "bytes_read": size}
    sample_bytes = max(1, min(sample_bytes, size))
    with path.open("rb") as stream:
        first = stream.read(sample_bytes)
        stream.seek(max(0, size - sample_bytes))
        last = stream.read(sample_bytes)
    digest = hashlib.sha256()
    digest.update(b"portable-sampled-fingerprint-v1\x00")
    digest.update(str(size).encode("ascii"))
    digest.update(b"\x00")
    digest.update(first)
    digest.update(last)
    return {
        "algorithm": "sha256",
        "value": digest.hexdigest(),
        "scope": "first_last_sample_with_size",
        "sample_bytes_per_end": sample_bytes,
        "bytes_read": len(first) + len(last),
        "file_size": size,
    }


def read_text(path: Path, max_chars: int) -> tuple[str, str, bool]:
    byte_limit = max_chars * 4
    with path.open("rb") as stream:
        data = stream.read(byte_limit + 1)
    truncated = len(data) > byte_limit
    data = data[:byte_limit]
    for encoding in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            return text[:max_chars], encoding, truncated or len(text) > max_chars
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")[:max_chars], "utf-8-replace", True


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {"bytes_hex": value[:64].hex(), "size": len(value)}
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    return str(value)


def html_table(rows: Iterable[Iterable[Any]]) -> str:
    rendered = []
    for row in rows:
        cells = "".join(f"<td>{html.escape('' if value is None else str(value))}</td>" for value in row)
        rendered.append(f"<tr>{cells}</tr>")
    return "<table>" + "".join(rendered) + "</table>"


def safe_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return clean or "artifact"
