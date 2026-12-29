"""Reusing persisted page observations of PDF and Office files."""

import json
import re

from filemem.agent.service import RunService


class StoredPageObservations(RunService):
    """Reusing persisted page observations of PDF and Office files."""

    def office_parsed(self, source_id, resolved, version,
                                          page_count, processing_fingerprint):
        """Restore same-version Office MinerU page units after partial calls."""
        document = self.run.app.store.db.execute(
            "SELECT id FROM documents WHERE source_id=? AND path=?",
            (source_id, str(resolved)),
        ).fetchone()
        if document is None:
            return {}
        receipt_rows = self.run.app.store.db.execute(
            "SELECT coverage FROM observation_manifests WHERE source_id=? AND path=? "
            "AND source_version=? AND representation='document' AND query_hash IS NULL "
            "ORDER BY created_at DESC LIMIT 32",
            (source_id, str(resolved), version),
        ).fetchall()
        index = {}
        for receipt in receipt_rows:
            try:
                coverage = json.loads(receipt["coverage"] or "{}")
                if (coverage.get("producer") != "builtin.office_r2.mineru"
                        or coverage.get("processing_fingerprint") != processing_fingerprint):
                    continue
                for unit in coverage.get("units", []):
                    if isinstance(unit, dict) and isinstance(unit.get("locator"), str):
                        index[unit["locator"]] = unit
                break
            except (TypeError, ValueError):
                continue
        rows = self.run.app.store.db.execute(
            "SELECT c.locator,c.text,o.metadata FROM chunks c "
            "JOIN evidence_units u ON u.id=c.id LEFT JOIN observations o ON o.evidence_id=c.id "
            "WHERE u.document_id=? AND u.version=? AND u.extractor='builtin.office_r2.mineru'",
            (document[0], version),
        ).fetchall()
        restored = {}
        for row in rows:
            try:
                metadata = json.loads(row["metadata"] or "{}")
            except (TypeError, ValueError):
                continue
            if not str(metadata.get("context") or "").endswith(
                    ":processing:" + processing_fingerprint):
                continue
            locator = str(row["locator"] or "")
            match = re.fullmatch(r"page:(\d+)", locator)
            if not match:
                continue
            page = int(match[1])
            if page_count and page > page_count:
                continue
            indexed = index.get(locator, {})
            restored[page] = {
                "locator": locator, "page": page,
                "observation": str(row["text"] or ""),
                "visual_markers": indexed.get("visual_markers", []),
            }
        return restored

    def pdf_parsed(self, source_id, resolved, version,
                                           processing_fingerprint):
        """Restore successful PDF MinerU page units for same-route resumption."""
        document = self.run.app.store.db.execute(
            "SELECT id FROM documents WHERE source_id=? AND path=?",
            (source_id, str(resolved)),
        ).fetchone()
        if document is None:
            return {}
        receipts = self.run.app.store.db.execute(
            "SELECT coverage FROM observation_manifests WHERE source_id=? AND path=? "
            "AND source_version=? AND representation='document' AND query_hash IS NULL "
            "ORDER BY created_at DESC LIMIT 32",
            (source_id, str(resolved), version),
        ).fetchall()
        unit_index = {}
        for receipt in receipts:
            try:
                coverage = json.loads(receipt["coverage"] or "{}")
            except (TypeError, ValueError):
                continue
            if (coverage.get("producer") != "builtin.mineru.portable"
                    or coverage.get("processing_fingerprint") != processing_fingerprint):
                continue
            for unit in coverage.get("units", []):
                if isinstance(unit, dict) and isinstance(unit.get("locator"), str):
                    unit_index[unit["locator"]] = unit
            break
        rows = self.run.app.store.db.execute(
            "SELECT eu.locator,eu.text,o.metadata FROM evidence_units eu "
            "JOIN observations o ON o.evidence_id=eu.id "
            "WHERE eu.document_id=? AND eu.version=? "
            "AND eu.extractor='builtin.mineru.portable'",
            (document[0], version),
        ).fetchall()
        restored = {}
        for row in rows:
            try:
                metadata = json.loads(row["metadata"] or "{}")
            except (TypeError, ValueError):
                continue
            if not str(metadata.get("context") or "").endswith(
                    ":processing:" + processing_fingerprint):
                continue
            locator = str(row["locator"] or "")
            match = re.fullmatch(r"page:(\d+)", locator)
            if not match:
                continue
            page = int(match[1])
            indexed = unit_index.get(locator, {})
            item = {
                "locator": locator, "page": page,
                "observation": str(row["text"] or ""),
                "visual_markers": indexed.get("visual_markers", []),
            }
            restored[page] = item
        return restored

    def pdf_parsed_coverage(self, source_id, resolved, version,
                                       processing_fingerprint):
        """Return the latest partial receipt for a matching PDF route."""
        rows = self.run.app.store.db.execute(
            "SELECT coverage FROM observation_manifests WHERE source_id=? AND path=? "
            "AND source_version=? AND representation='document' AND query_hash IS NULL "
            "ORDER BY created_at DESC LIMIT 32",
            (source_id, str(resolved), version),
        ).fetchall()
        for row in rows:
            try:
                coverage = json.loads(row["coverage"] or "{}")
            except (TypeError, ValueError):
                continue
            if (coverage.get("producer") == "builtin.mineru.portable"
                    and coverage.get("processing_fingerprint") == processing_fingerprint):
                return coverage
        return {}

    @staticmethod
    def next_page_batch(pages, completed=(), limit=8):
        """Select the next bounded page batch without repeating prior work."""
        done = {page for page in completed if type(page) is int and page > 0}
        ordered = sorted({page for page in pages if type(page) is int and page > 0})
        return [page for page in ordered if page not in done][:max(0, int(limit))]

    @staticmethod
    def page_coverage(pages, completed, *, upstream_complete=True):
        """Build a receipt against all marked pages, not the current batch."""
        expected = sorted({page for page in pages if type(page) is int and page > 0})
        processed = sorted(set(expected) & {
            page for page in completed if type(page) is int and page > 0
        })
        omitted = [page for page in expected if page not in set(processed)]
        coverage = {
            "processed_units": len(processed),
            "expected_units": len(expected),
            "processed_pages": processed,
            "omitted_pages": omitted,
            "upstream_document_complete": bool(upstream_complete),
        }
        coverage["truncated"] = bool(omitted) or not upstream_complete
        return coverage

    def pdf_viewed(self, source_id, resolved, version,
                                           pages, processing_fingerprint):
        """Load same-version per-page visual observations for bounded resumption."""
        page_set = set(pages)
        if not page_set:
            return {}
        row = self.run.app.store.db.execute(
            "SELECT id FROM documents WHERE source_id=? AND path=?",
            (source_id, str(resolved)),
        ).fetchone()
        if row is None:
            return {}
        rows = self.run.app.store.db.execute(
            "SELECT eu.locator,eu.text,o.metadata FROM evidence_units eu "
            "LEFT JOIN observations o ON o.evidence_id=eu.id WHERE eu.document_id=? "
            "AND eu.version=? AND eu.extractor='builtin.pdf.visual'",
            (row[0], version),
        ).fetchall()
        persisted = {}
        for unit in rows:
            try:
                metadata = json.loads(unit["metadata"] or "{}")
            except (TypeError, ValueError):
                continue
            if not str(metadata.get("context") or "").endswith(
                    ":processing:" + processing_fingerprint):
                continue
            match = re.fullmatch(r"page:(\d+):visual", str(unit["locator"] or ""))
            if match and int(match[1]) in page_set:
                persisted[int(match[1])] = str(unit["text"] or "")
        return persisted

    def office_viewed(self, source_id, resolved, version,
                                              pages, processing_fingerprint):
        """Load current-version Office visual page units for safe resumption."""
        page_set = set(pages)
        if not page_set:
            return {}
        row = self.run.app.store.db.execute(
            "SELECT id FROM documents WHERE source_id=? AND path=?",
            (source_id, str(resolved)),
        ).fetchone()
        if row is None:
            return {}
        rows = self.run.app.store.db.execute(
            "SELECT eu.locator,eu.text,o.metadata FROM evidence_units eu "
            "LEFT JOIN observations o ON o.evidence_id=eu.id WHERE eu.document_id=? "
            "AND eu.version=? AND eu.extractor='builtin.office.visual'",
            (row[0], version),
        ).fetchall()
        persisted = {}
        for unit in rows:
            try:
                metadata = json.loads(unit["metadata"] or "{}")
            except (TypeError, ValueError):
                continue
            if not str(metadata.get("context") or "").endswith(
                    ":processing:" + processing_fingerprint):
                continue
            match = re.fullmatch(r"office:(\d+):visual", str(unit["locator"] or ""))
            if match and int(match[1]) in page_set:
                persisted[int(match[1])] = str(unit["text"] or "")
        return persisted

    @staticmethod
    def pptx_promotion_limit(remaining_seconds):
        """Return the bounded number of Office targets safe for the deadline."""
        return 2 if remaining_seconds >= 150 else 1
