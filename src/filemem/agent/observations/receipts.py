"""Receipts of how much of a file one perception pass covered."""

import hashlib
import json
import time

from filemem.agent.observations.store import binding_digest
from filemem.agent.perception.query_keys import normalized_query_hash
from filemem.agent.service import RunService
from filemem.errors import FileMemError

_COMPLETE = {"ok", "complete"}


def _evidence_ids(unit):
    """Return the distinct evidence ids of a result or unit, in order."""
    ids = [item.get("id") or item.get("evidence_id")
           for item in unit.get("evidence", []) if isinstance(item, dict)]
    return list(dict.fromkeys(value for value in ids if isinstance(value, str) and value))


def _unit_index(result):
    """Describe each unit, so that a later run can rebuild the result from storage."""
    index = []
    for unit in result.get("observations") or result.get("frames") or []:
        ids = _evidence_ids(unit) if isinstance(unit, dict) else []
        if not ids:
            continue
        entry = {"evidence_id": ids[0]}
        if isinstance(unit.get("locator"), str):
            entry["locator"] = unit["locator"]
        if type(unit.get("page")) is int and unit["page"] > 0:
            entry["page"] = unit["page"]
        if isinstance(unit.get("visual_markers"), list):
            entry["visual_markers"] = sorted({
                marker for marker in unit["visual_markers"] if isinstance(marker, str) and marker})
        index.append(entry)
    return index


def _has_missing_work(coverage):
    expected = int(coverage.get("expected_units") or 0)
    return (
        bool(coverage.get("truncated")) or bool(coverage.get("omitted_ranges"))
        or int(coverage.get("failed_units") or 0) > 0
        or 0 < expected > int(coverage.get("processed_units") or 0)
    )


class ObservationReceipts(RunService):
    """Receipts of how much of a file one perception pass covered."""

    def save(self, source_id, resolved, result, producer,
             query_hash_override=None, processing_fingerprint=None):
        """Store the receipt of a whole pass, separately from its units."""
        mode = result.get("mode")
        if not isinstance(mode, str) or not mode:
            return
        version = self.run.app._content_hash(resolved)
        binding = result.get("_source_metadata_binding")
        if binding is not None and not self.run.app._source_metadata_current(binding):
            raise FileMemError("Observation metadata changed before receipt publication.", "stale_evidence", 4)
        if result.get("source_version") not in (None, version):
            raise FileMemError("Observation source changed before receipt publication.", "stale_evidence", 4)
        query_hash = query_hash_override
        if query_hash is None:
            query_hash = normalized_query_hash(result.get("query"))
        scope = "\0" + binding_digest(binding) if binding is not None else ""
        identifier = "manifest:" + hashlib.sha256(
            f"{source_id}\0{resolved}\0{version}\0{mode}\0{query_hash or ''}\0{producer}\0{processing_fingerprint or ''}{scope}".encode()
        ).hexdigest()
        coverage = self._coverage(result, producer, mode, processing_fingerprint, binding)
        status, warnings = str(result.get("status") or "unknown"), list(result.get("warnings") or [])
        if status in _COMPLETE and _has_missing_work(coverage):
            # A pass that skipped work must not be reused as a complete one,
            # whatever status its producer reported.
            status = "partial"
            if "coverage_partial" not in warnings:
                warnings.append("coverage_partial")
        with self.run.app.lock, self.run.app.store.db:
            if self._is_less_complete(identifier, version, status, coverage.get("observation_ids", [])):
                return
            self.run.app.store.db.execute(
                "INSERT OR REPLACE INTO observation_manifests "
                "(id,source_id,path,source_version,representation,query_hash,status,coverage,warnings,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (identifier, source_id, str(resolved), version, mode, query_hash,
                 status,
                 json.dumps(coverage, sort_keys=True),
                 json.dumps(warnings, sort_keys=True), time.time()),
            )

    def _coverage(self, result, producer, mode, fingerprint, binding):
        """Extend the producer's coverage with what reuse needs to check."""
        coverage = dict(result.get("coverage") or {})
        if result.get("query_dependency") is not None:
            coverage["query_dependency"] = result["query_dependency"]
        if binding is not None:
            coverage["source_metadata_binding"] = binding
        coverage.setdefault("producer", producer)
        if fingerprint:
            coverage["processing_fingerprint"] = fingerprint
            coverage["producer_identity"] = self.run.observation_identity.producer_identity(
                producer, mode, fingerprint)
        ids, units = _evidence_ids(result), _unit_index(result)
        if ids:
            coverage["observation_ids"] = ids
        if units:
            coverage["unit_index_version"] = 1
            coverage["units"] = units
        return coverage

    def _is_less_complete(self, identifier, version, status, observation_ids):
        """Whether the stored receipt of the same request covers strictly more.

        A complete status counts first, then the number of units. The stored
        receipt only wins while all its units still exist for this file version.
        """
        db = self.run.app.store.db
        row = db.execute(
            "SELECT status,coverage,source_version FROM observation_manifests WHERE id=?",
            (identifier,)).fetchone()
        if row is None or row["source_version"] != version:
            return False
        try:
            stored = json.loads(row["coverage"] or "{}").get("observation_ids") or []
        except (TypeError, ValueError, AttributeError):
            return False
        if not isinstance(stored, list) or not all(isinstance(item, str) for item in stored):
            return False
        if stored:
            intact = db.execute(
                "SELECT COUNT(DISTINCT c.id) FROM chunks c JOIN documents d ON d.id=c.document_id "
                "WHERE d.version=? AND c.id IN (%s)" % ",".join("?" for _ in stored),
                (version, *stored)).fetchone()[0]
            if intact != len(set(stored)):
                return False
        return ((row["status"] in _COMPLETE, len(set(stored)))
                > (status in _COMPLETE, len(set(observation_ids))))
