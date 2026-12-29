"""Owner-only, version-bound inspection of existing representations. No parsing."""
import hashlib
import json
import os
import stat
from pathlib import Path

from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.knowledge.evidence.observations import resolution


def read_details(app, source_id, document_id, version, representation, offset, limit,
                 representation_id):
    if (any(not isinstance(value, str) or not 1 <= len(value) <= 128
            for value in (source_id, document_id, version))
            or representation not in ("R0", "R1")
            or type(offset) is not int or not 0 <= offset <= 256 * 1024 * 1024
            or type(limit) is not int or not 1 <= limit <= 16000
            or (representation_id is not None and
                (not isinstance(representation_id, str) or len(representation_id) != 64))
            or (offset and not representation_id)):
        raise FileMemError("Invalid evidence details request or missing page identity.", "invalid_input", 2)
    with app.lock:
        row = app.store.db.execute(
            "SELECT d.*, f.metadata, f.status, f.reason FROM documents d "
            "JOIN file_catalog f ON f.id=d.id AND f.source_id=d.source_id AND f.path=d.path "
            "WHERE d.id=? AND d.source_id=?", (document_id, source_id),
        ).fetchone()
        if row is None:
            raise FileMemError("Stored document unavailable for this reference.", "evidence_unavailable", 4)
        source = app._source(source_id)
        path = Path(row["path"])

        def validate_access():
            if not app._allowed(path, source):
                raise FileMemError("Evidence access is unavailable.", "permission_denied", 4)
            try:
                info = safe_stat(path)
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                        or not os.access(path, os.R_OK, effective_ids=True)):
                    raise OSError()
                return identity(info)
            except OSError as exc:
                raise FileMemError("Evidence file is unavailable.", "permission_denied", 4) from exc

        before = validate_access()
        metadata = json.loads(row["metadata"])
        if row["version"] != version or before != tuple(metadata.get("signature", ())):
            raise FileMemError("Evidence changed; obtain a current reference after reindexing.", "stale_evidence", 1)
        extraction = app.store.db.execute(
            "SELECT version, extractor, extractor_version, media_type, locator_kind "
            "FROM extracted_text WHERE document_id=?", (document_id,),
        ).fetchone()
        if extraction and extraction["version"] != version:
            raise FileMemError("Stored extraction version changed.", "stale_evidence", 1)
        level = resolution(extraction["extractor"]) if extraction else "unknown"
        token = hashlib.sha256(json.dumps(
            [source_id, document_id, version, row["metadata"],
             dict(extraction) if extraction else None, app.store.revision()],
            sort_keys=True,
        ).encode()).hexdigest()
        if representation_id is not None and token != representation_id:
            raise FileMemError("Representation changed; reopen its details.", "stale_evidence", 1)
        result = {
            "source_id": source_id, "document_id": document_id, "version": version,
            "representation_id": token,
            "r0": {"level": "R0", "path": str(path),
                   **{key: (str(metadata[key]) if key.endswith('_ns') and metadata.get(key) is not None
                            else metadata.get(key)) for key in (
                       "size_bytes", "extension", "mtime_ns", "ctime_ns", "birthtime_ns", "observed_at")},
                   "status": row["status"], "reason": row["reason"]},
            "stored_representation": {"level": level,
                "extractor": extraction["extractor"] if extraction else None,
                "extractor_version": extraction["extractor_version"] if extraction else None,
                "media_type": extraction["media_type"] if extraction else None},
            "r1": {"available": level == "R1", "state": "available" if level == "R1" else "unavailable",
                   "reason": None if level == "R1" else "No retained R1 text representation; viewing does not run ingestion."},
        }
        if representation == "R1" and level == "R1":
            # Existing source-version algorithm is bounded by format-specific caps.
            # No parser/provider runs here. Recheck identity after hashing and reading.
            try:
                current_version = app._content_hash(path)
            except (OSError, UnicodeError, FileMemError) as exc:
                raise FileMemError("Evidence content is unavailable.", "stale_evidence", 1) from exc
            if current_version != version:
                raise FileMemError("Evidence content changed; reindex before reading.", "stale_evidence", 1)
            page = app.store.db.execute(
                "SELECT substr(text, ?, ?) AS text, length(text) AS total, "
                "length(substr(text,1,?))-length(replace(substr(text,1,?),char(10),''))+1 AS start_line "
                "FROM extracted_text WHERE document_id=?",
                (offset + 1, limit, offset, offset, document_id),
            ).fetchone()
            if offset > page["total"]:
                raise FileMemError("Offset exceeds stored text length.", "invalid_input", 2)
            text = page["text"]
            end_line = page["start_line"] + text.count("\n") - int(text.endswith("\n"))
            locators = app.store.db.execute(
                "SELECT start_line,end_line,substr(locator,1,1000) AS locator, length(locator)>1000 AS locator_truncated FROM chunks "
                "WHERE document_id=? AND end_line>=? AND start_line<=? ORDER BY start_line,rowid LIMIT 101",
                (document_id, page["start_line"], end_line),
            ).fetchall()
            result["r1"].update({
                "state": "empty" if not page["total"] else "ready", "text": text,
                "offset": offset, "next_offset": offset + len(text) if offset + len(text) < page["total"] else None,
                "total_chars": page["total"], "start_line": page["start_line"], "end_line": end_line,
                "locators": [dict(item) for item in locators[:100]], "locators_truncated": len(locators) > 100,
                "warnings": [str(value)[:1000] for value in metadata.get("warnings", [])[:20]],
                "warnings_truncated": len(metadata.get("warnings", [])) > 20 or any(
                    len(str(value)) > 1000 for value in metadata.get("warnings", [])[:20]),
                "coverage": "Stored extraction only; line bounds refer to extracted text. Character pages may split lines. Not proof of complete extraction or factual support.",
            })
        if validate_access() != before:
            raise FileMemError("Evidence changed while reading.", "stale_evidence", 1)
        return result
