"""Storing observations as searchable text of their document."""

import hashlib
import json
import re
import time
from pathlib import Path

from filemem.agent.perception.query_keys import normalized_query_hash
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat

_EXTRACTOR_VERSION = "portable-v1"
_METADATA_EXTRACTOR = "builtin.metadata"
_PDF_PRODUCERS = {"builtin.mineru.portable", "builtin.pdf.visual", "builtin.document.portable"}
_TIME_LOCATOR = re.compile(r"^(time|segment):([0-9.]+)-([0-9.]+)s$")
_SCREEN_LOCATOR = re.compile(r"^screen:([0-9.]+),([0-9.]+)s$")


def _is_speech(producer):
    return producer.startswith("builtin.asr")


def _locator_metadata(locator):
    """Return the time range or sampled moments that a locator names."""
    match = _TIME_LOCATOR.match(locator or "")
    if match:
        times = {"start_seconds": float(match.group(2)), "end_seconds": float(match.group(3))}
        return times if match.group(1) == "time" else {**times, "segment_locator": locator}
    match = _SCREEN_LOCATOR.match(locator or "")
    if match:
        return {"sampled_timestamps": [float(match.group(1)), float(match.group(2))],
                "sampled_frames_only": True, "full_timeline": False}
    return {}


def _representation(producer, query_hash):
    if query_hash:
        return "query-conditioned"
    if _is_speech(producer):
        return "audio"
    if producer.startswith(("builtin.vision", "builtin.office.visual", "builtin.pdf.visual")):
        return "visual"
    return "generic"


class ObservationArchive(RunService):
    """Storing observations as searchable text of their document."""

    def save(self, item, producer, context=None, metadata_binding=None,
             query_hash=None, query_dependency=None):
        """Store one observation and return its indexed fields.

        Returns None when the file is no longer allowed or is not the version
        that was observed. Saving the same observation again changes nothing.
        """
        with self.run.app.lock:
            if not self.run.app._allowed(Path(item.path), self.run.app._source(item.source_id)):
                return None
        with self.run.app._representation_write(item.source_id, item.path, item.version):
            if metadata_binding is not None and not self.run.app._source_metadata_current(metadata_binding):
                raise FileMemError("Observation metadata changed before persistence.", "stale_evidence", 4)
            document_id = self._document_for(item, producer)
            if document_id is None:
                return None
            stored = self._stored(item.id)
            if stored is None:
                metadata = {"context": context} if context else {}
                if query_dependency is not None:
                    metadata["query_dependency"] = query_dependency
                if metadata_binding is not None:
                    metadata["source_metadata_binding"] = metadata_binding
                metadata.update(_locator_metadata(item.locator))
                if query_hash is None:
                    # Other contexts describe the producer, not a user question.
                    is_query = (context or "").startswith(("query:", "pdf-visual-query:"))
                    query_hash = normalized_query_hash(context.split(":", 1)[1] if is_query else "")
                metadata["query_hash"] = query_hash
                start_line = self._add_chunk(document_id, item)
                self._add_document_text(document_id, item, producer)
                self._add_records(document_id, item, producer, start_line, metadata)
                stored = self._stored(item.id)
            return stored

    @property
    def _db(self):
        return self.run.app.store.db

    def _stored(self, item_id):
        row = self._db.execute(
            "SELECT document_id,start_line,end_line,text,locator FROM chunks WHERE id=?", (item_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def _document_for(self, item, producer):
        """Return the id of the document row for the observed version, or None."""
        row = self._db.execute(
            "SELECT d.id, d.version, et.extractor "
            "FROM documents d LEFT JOIN extracted_text et ON et.document_id=d.id "
            "WHERE d.source_id=? AND d.path=?",
            (item.source_id, item.path),
        ).fetchone()
        if row is None:
            return self._create_document(item, producer)
        if row["version"] == item.version:
            return row["id"]
        if row["extractor"] == _METADATA_EXTRACTOR and self._live_catalog_entry(item) is not None:
            return self._replace_placeholder(row["id"], item.version)
        return None

    def _live_catalog_entry(self, item, producer=None):
        """Return the catalog row if it and the observation both match the live file.

        The row must be for a file known only by its metadata. For a new
        document it may also be a PDF whose native parser failed: the
        observation is still valid, and the recorded failure stays.
        """
        path = Path(item.path)
        try:
            if not self.run.app._allowed(path, self.run.app._source(item.source_id)):
                return None
            entry = self._db.execute(
                "SELECT id,metadata,status,reason FROM file_catalog WHERE source_id=? AND path=?",
                (item.source_id, item.path),
            ).fetchone()
            if entry is None:
                return None
            state = (entry["status"], entry["reason"])
            is_failed_pdf = (state == ("failed", "parser_error") and path.suffix.lower() == ".pdf"
                             and producer in _PDF_PRODUCERS)
            if ((state == ("metadata", "metadata_only") or is_failed_pdf)
                    and tuple(json.loads(entry["metadata"])["signature"]) == identity(safe_stat(path))
                    and self.run.app._content_hash(path) == item.version):
                return entry
        except (OSError, KeyError, TypeError, ValueError, FileMemError):
            pass
        return None

    def _create_document(self, item, producer):
        """Create the missing document row of a file that only the catalog knows."""
        entry = self._live_catalog_entry(item, producer)
        document_id = hashlib.sha256(f"{item.source_id}{item.path}".encode()).hexdigest()
        if entry is None or entry["id"] != document_id:
            return None
        self._db.execute(
            "INSERT INTO documents(id,source_id,path,version,level) VALUES(?,?,?,?,?)",
            (document_id, item.source_id, item.path, item.version, 2),
        )
        self._db.execute(
            "INSERT INTO path_fts(document_id,path,basename,components) VALUES(?,?,?,?)",
            (document_id, *self.run.app._path_fts_fields(item.path)),
        )
        return document_id

    def _replace_placeholder(self, document_id, version):
        """Drop the metadata text of a file now that its content was observed.

        Placeholders are versioned by file status, observations by content.
        """
        for statement in (
            "DELETE FROM chunk_fts WHERE id IN (SELECT id FROM chunks WHERE document_id=?)",
            "DELETE FROM chunks WHERE document_id=?",
            "DELETE FROM evidence_units WHERE document_id=?",
        ):
            self._db.execute(statement, (document_id,))
        self._db.execute("UPDATE documents SET version=?,level=2 WHERE id=?", (version, document_id))
        return document_id

    def _add_chunk(self, document_id, item):
        """Append the observation after the document's last line."""
        last = self._db.execute(
            "SELECT COALESCE(MAX(end_line), 0) FROM chunks WHERE document_id=?", (document_id,),
        ).fetchone()[0]
        text = item.text or ""
        start = int(last) + 1
        self._db.execute(
            "INSERT INTO chunks(id, document_id, start_line, end_line, text, locator) VALUES(?,?,?,?,?,?)",
            (item.id, document_id, start, start + max(0, len(text.splitlines()) - 1), text, item.locator),
        )
        self._db.execute("INSERT INTO chunk_fts(id, text) VALUES(?, ?)", (item.id, text))
        self._db.execute("UPDATE documents SET level=MAX(level, ?) WHERE id=?", (2, document_id))
        return start

    def _add_document_text(self, document_id, item, producer):
        """Add the observation to the full text; it replaces a metadata placeholder."""
        text = item.text or ""
        if not text.strip():
            return
        text = f"[{item.locator}]\n{text}"
        current = self._db.execute(
            "SELECT text,extractor FROM extracted_text WHERE document_id=?", (document_id,)
        ).fetchone()
        if current is not None and current["extractor"] != _METADATA_EXTRACTOR:
            self._db.execute(
                "UPDATE extracted_text SET version=?, text=? WHERE document_id=?",
                (item.version, current["text"].rstrip() + "\n\n" + text, document_id),
            )
            return
        self._db.execute(
            "INSERT INTO extracted_text "
            "(document_id,version,extractor,extractor_version,media_type,locator_kind,text) "
            "VALUES(?,?,?,?,?,?,?) ON CONFLICT(document_id) DO UPDATE SET "
            "version=excluded.version,extractor=excluded.extractor,"
            "extractor_version=excluded.extractor_version,media_type=excluded.media_type,"
            "locator_kind=excluded.locator_kind,text=excluded.text",
            (document_id, item.version, producer, _EXTRACTOR_VERSION,
             "audio/transcript" if _is_speech(producer) else "application/x-filemem-observation",
             "time" if (item.locator or "").startswith("time:") else "observation", text),
        )

    def _add_records(self, document_id, item, producer, start_line, metadata):
        """Store the evidence unit and the observation with its origin."""
        text, encoded = item.text or "", json.dumps(metadata, sort_keys=True)
        self._db.execute(
            "INSERT OR IGNORE INTO evidence_units VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (item.id, document_id, item.version, start_line,
             "audio" if _is_speech(producer) else "observation",
             item.locator or "observation", text, encoded, producer, _EXTRACTOR_VERSION, "[]"),
        )
        observation_id = "om_" + hashlib.sha256(
            f"{item.source_id}\0{item.path}\0{item.version}\0{item.id}\0{producer}".encode()
        ).hexdigest()
        query_hash = metadata["query_hash"]
        self._db.execute(
            "INSERT OR IGNORE INTO observations "
            "(id,evidence_id,source_version,content_hash,extractor,extractor_version,resolution,policy_version,created_at,representation,query_hash,metadata) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (observation_id, item.id, item.version, hashlib.sha256(text.encode()).hexdigest(),
             producer, _EXTRACTOR_VERSION, "full", "observation-memory-v1", time.time(),
             _representation(producer, query_hash), query_hash, encoded),
        )
