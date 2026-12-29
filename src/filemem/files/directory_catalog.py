"""Pure summaries of caller-authorized directory observations and catalog rows.

This module does not discover paths, authorize rows, or establish completeness.
The application must supply live-valid rows and describe its observation bounds.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any


TIME_BASIS = "explicit_source_created_and_modified_at"


def _relative_path(value: object, *, directory: bool) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("expected a canonical source-relative POSIX path")
    if directory and value == ".":
        return value
    if value.startswith("/"):
        raise ValueError("absolute paths are not catalog-relative")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("ambiguous or traversing catalog path")
    return value


def _explicit_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def summarize_directories(
    source_id: str,
    directories: Iterable[str],
    files: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize only supplied rows, recursively, for observed directories.

    Repeated identical directory observations are idempotent. File paths must be
    unique and canonical; duplicates are rejected even if their metadata agrees.
    Missing parent observations are not synthesized. ``parent`` is a lexical
    relationship, not a claim that the parent was observed. Histograms and time
    extrema cover recursive file membership; direct membership has its own count.
    Inputs are not mutated. There is no filesystem I/O or implicit timestamp,
    modality, source-content digest, or completeness inference.
    """
    if not isinstance(source_id, str) or not source_id or "\0" in source_id:
        raise ValueError("source_id must be a nonempty NUL-free string")
    summaries: dict[str, dict[str, Any]] = {}
    extrema: dict[str, tuple[datetime | None, datetime | None]] = {}
    for value in directories:
        path = _relative_path(value, directory=True)
        parent = None if path == "." else (path.rpartition("/")[0] or ".")
        summaries[path] = {
            "id": hashlib.sha256(f"{source_id}\0directory\0{path}".encode()).hexdigest(),
            "source_id": source_id,
            "path": path,
            "parent": parent,
            "n_files": 0,
            "n_files_direct": 0,
            "modality_hist": {},
            "t_min": None,
            "t_max": None,
            "time_unknown_files": 0,
            "time_basis": TIME_BASIS,
        }
        extrema[path] = (None, None)
    seen: set[str] = set()
    for file in files:
        if not isinstance(file, dict) or not isinstance(file.get("metadata"), dict):
            raise ValueError("catalog files require a path and metadata dictionary")
        path = _relative_path(file.get("path"), directory=False)
        if path in seen:
            raise ValueError("duplicate catalog file path")
        seen.add(path)
        metadata = file["metadata"]
        modality = metadata.get("modality")
        if not isinstance(modality, str) or not modality.strip():
            modality = "unknown"
        times = [
            stamp for key in ("source_created_at", "source_modified_at")
            if (stamp := _explicit_time(metadata.get(key))) is not None
        ]
        direct_parent = path.rpartition("/")[0] or "."
        parent = direct_parent
        while True:
            if parent in summaries:
                summary = summaries[parent]
                summary["n_files"] += 1
                summary["n_files_direct"] += int(parent == direct_parent)
                histogram = summary["modality_hist"]
                histogram[modality] = histogram.get(modality, 0) + 1
                summary["time_unknown_files"] += int(not times)
                if times:
                    low, high = extrema[parent]
                    extrema[parent] = (
                        min(times + ([low] if low is not None else [])),
                        max(times + ([high] if high is not None else [])),
                    )
            if parent == ".":
                break
            parent = parent.rpartition("/")[0] or "."
    for path, summary in summaries.items():
        low, high = extrema[path]
        summary["t_min"] = low.isoformat() if low is not None else None
        summary["t_max"] = high.isoformat() if high is not None else None
        summary["modality_hist"] = dict(sorted(summary["modality_hist"].items()))
    return [summaries[path] for path in sorted(summaries)]
