"""Reading indexed documents and reusable observations."""

import hashlib
import json
import math
import os
import re
import stat
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from filemem.errors import FileMemError
from filemem.ingestion.diagnostics import diagnostic
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES, text_segment_spans, supports
from filemem.ingestion.capabilities import CAPABILITIES
from filemem.ingestion.speech.audio import MAX_AUDIO_BYTES
from filemem.knowledge.policy.contracts import Evidence, EvidenceUnit
from filemem.core.security import absolute, read_bytes, hash_file, MAX_PDF_BYTES, media_signature
from filemem.app.limits import (
    MAX_IMAGE_BYTES,
)


class DocumentUseCases:
    """Reading indexed documents and reusable observations."""

    def evidence_details(
        self, source_id: str, document_id: str, version: str,
        representation: str = "R0", offset: int = 0, limit: int = 4000,
        representation_id: str | None = None,
    ):
        """Inspect stored metadata/text through owner access and freshness checks."""
        from filemem.files.evidence_details import read_details

        return read_details(self, source_id, document_id, version, representation,
                            offset, limit, representation_id)

    def read_document(
        self, source_id: str, path: str = ".", start_line: int = 1, limit: int = 5
    ):
        if (
            type(start_line) is not int
            or start_line < 1
            or type(limit) is not int
            or not 1 <= limit <= 10
        ):
            raise FileMemError(
                "Use a positive extracted start_line and limit 1–10.", "invalid_tool", 2
            )
        with self.lock:
            source = self._source(source_id)
            root = Path(source["root"])
            candidate = absolute(root / path) if root.is_dir() else root
            if (not root.is_dir() and path != ".") or not self._allowed(
                candidate, source
            ):
                raise FileMemError(
                    "Document path is outside permitted scope.", "permission_denied", 4
                )
            row = self.store.db.execute(
                "SELECT * FROM documents WHERE source_id=? AND path=?",
                (source_id, str(candidate)),
            ).fetchone()
            relative_path = candidate.relative_to(root).as_posix()
            if row is None:
                # This is file-specific processing metadata, not an assertion
                # that the source is empty. Never expose stale catalog reasons.
                try:
                    info = safe_stat(candidate)
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or info.st_nlink != 1
                        or not os.access(candidate, os.R_OK, effective_ids=True)
                    ):
                        raise OSError()
                except OSError as exc:
                    raise FileMemError(
                        "Document is unavailable or unreadable.", "permission_denied", 4
                    ) from exc
                catalog = self.store.db.execute(
                    "SELECT metadata,status,reason FROM file_catalog WHERE source_id=? AND path=?",
                    (source_id, str(candidate)),
                ).fetchone()
                status = {"state": "not_indexed", "reason": None,
                          "next_action": "Wait for pending ingestion or explicitly index this source."}
                if catalog:
                    metadata = json.loads(catalog["metadata"])
                    if tuple(metadata["signature"]) != identity(info):
                        status = {"state": "stale_catalog", "reason": None,
                                  "next_action": "File changed since the last ingestion attempt; explicitly reindex before drawing conclusions."}
                    else:
                        reason = catalog["reason"]
                        status = {"state": catalog["status"], "reason": reason,
                                  "diagnostic": diagnostic(reason)}
                    status["level"] = metadata.get("level")
                return {"evidence": [], "truncated": False, "warnings": [], "notices": [],
                        "document_status": {"source_id": source_id, "path": relative_path, **status},
                        "coverage": "No current indexed text for this file. Processing status is metadata, not proof of empty content. Reading does not retry ingestion or upload data."}
            records = self.store.db.execute(
                "SELECT c.id, d.source_id, c.document_id, d.version, d.path, c.start_line, c.end_line, c.text, c.locator, et.extractor AS extractor FROM chunks c JOIN documents d ON d.id=c.document_id LEFT JOIN extracted_text et ON et.document_id=c.document_id WHERE d.id=? AND c.end_line>=? ORDER BY c.start_line, c.rowid LIMIT ?",
                (row["id"], start_line, limit + 1),
            ).fetchall()
            evidence = []
            for record in records[:limit]:
                raw = dict(record)
                raw.pop("extractor", None)
                item = Evidence(**raw)
                producer = self.observation_memory.provenance(item)
                if producer is None or not producer["query_agnostic"]:
                    continue
                evidence.append(replace(item, certifies=self.certification_for(
                    item, producer["extractor"])))
            self._validate_evidence_batch(evidence)
            if (
                not evidence
                and self._content_hash(candidate) != row["version"]
                and self._signature_version(candidate) != row["version"]
            ):
                raise FileMemError("Document changed; re-index.", "stale_evidence", 4)
            metadata = self.store.db.execute(
                "SELECT metadata FROM file_catalog WHERE id=?", (row["id"],)
            ).fetchone()
            details = json.loads(metadata[0]) if metadata else {}
            truncated = len(records) > limit
            # Several 4 KiB pieces may share one extracted line range. A line
            # cursor must never advertise a continuation that repeats or skips
            # those pieces. A focused read is needed in that case.
            next_line = records[limit]["start_line"] if truncated else None
            overlapping = truncated and next_line <= max((item.end_line for item in evidence), default=start_line - 1)
            return {
                "evidence": evidence,
                "start_line": start_line,
                "limit": limit,
                "next_start_line": None if overlapping else next_line,
                "continuation": (
                    "line_cursor_unavailable" if overlapping else
                    "more" if truncated else "end"
                ),
                "document_status": {"source_id": source_id, "path": relative_path,
                                    "level": row["level"],
                                    "state": "ready" if evidence else "empty" if start_line == 1 else "range_empty"},
                "truncated": truncated,
                "warnings": details.get("warnings", []),
                "notices": details.get("notices", []),
                "coverage": "Indexed extracted text; line numbers refer to the extraction. Page/part markers are in the text. Annotations are stored separately, not current assertions.",
            }

    def document_definitions(self, source_id: str, path: str, terms, limit: int = 3):
        """Indexed chunks of one document that define any of ``terms``.

        Matches only explicit definition forms ("Term" means / shall mean /
        has the meaning / is defined as) inside the same document version as
        a focused read. Returns ordinary query-agnostic Evidence with the same
        provenance and certification checks as read_document; no model call.
        """
        terms = [t for t in dict.fromkeys(terms) if isinstance(t, str) and 2 < len(t) <= 80][:12]
        if not terms or not 1 <= limit <= 5:
            return []
        patterns = [re.compile(
            r"[\"\u201c\u2018']" + re.escape(term) + r"[\"\u201d\u2019']\s*(?:\)\s*)?(?:,\s*)?"
            r"(?:means|shall mean|has the meaning|shall have the meaning|is defined|refers to)",
            re.I) for term in terms]
        with self.lock:
            source = self._source(source_id)
            root = Path(source["root"])
            candidate = absolute(root / path) if root.is_dir() else root
            if not self._allowed(candidate, source):
                raise FileMemError("Document path is outside permitted scope.", "permission_denied", 4)
            row = self.store.db.execute(
                "SELECT id FROM documents WHERE source_id=? AND path=?",
                (source_id, str(candidate)),
            ).fetchone()
            if row is None:
                return []
            clauses = " OR ".join("c.text LIKE ?" for _ in terms)
            records = self.store.db.execute(
                "SELECT c.id, d.source_id, c.document_id, d.version, d.path, c.start_line, c.end_line, "
                "c.text, c.locator, et.extractor AS extractor FROM chunks c JOIN documents d ON d.id=c.document_id "
                "LEFT JOIN extracted_text et ON et.document_id=c.document_id WHERE d.id=? AND (" + clauses + ") "
                "ORDER BY c.start_line, c.rowid LIMIT 200",
                (row["id"], *[f"%{term}%" for term in terms]),
            ).fetchall()
            evidence, defined = [], set()
            for record in records:
                hits = {terms[i] for i, pattern in enumerate(patterns) if pattern.search(record["text"])}
                if not hits - defined:
                    continue
                raw = dict(record)
                raw.pop("extractor", None)
                item = Evidence(**raw)
                producer = self.observation_memory.provenance(item)
                if producer is None or not producer["query_agnostic"]:
                    continue
                evidence.append(replace(item, certifies=self.certification_for(item, producer["extractor"])))
                defined |= hits
                if len(evidence) >= limit:
                    break
            if evidence:
                self._validate_evidence_batch(evidence)
            return evidence

    def pdf_navigation(self, evidence, query, *, start_line=None):
        """Rank PDF pages intersecting already selected, current text evidence."""
        first = evidence[0]
        with self.lock:
            self._validate_evidence_batch(evidence)
            extraction = self.store.db.execute(
                "SELECT ed.payload, json_extract(f.metadata, '$.native_inventory') AS inventory "
                "FROM documents d "
                "LEFT JOIN extraction_details ed ON d.id=ed.document_id "
                "LEFT JOIN file_catalog f ON f.id=d.id "
                "WHERE d.id=? AND d.source_id=? AND d.path=? AND d.version=?",
                (first.document_id, first.source_id, first.path, first.version),
            ).fetchone()
        terms = set(re.findall(r"\w+", query.lower()))
        visible_terms = [terms.intersection(re.findall(r"\w+", item.text.lower()))
                         for item in evidence]
        pages = {}
        located_text_pages = set()
        if extraction is not None and extraction["payload"]:
            segments = json.loads(extraction["payload"]).get("segments", [])
            spans = list(text_segment_spans(segments))
            word_pages = Counter()
            if terms:
                for segment, _, _, _ in spans:
                    word_pages.update(terms.intersection(re.findall(r"\w+", segment["text"].lower())))
            for segment, start, end, lines in spans:
                locator = re.fullmatch(r"page:([1-9][0-9]{0,3}|10000)", str(segment.get("locator")))
                if locator is None:
                    continue
                page = int(locator[1])
                located_text_pages.add(page)
                for rank, item in enumerate(evidence):
                    lower, upper = max(start, item.start_line), min(end, item.end_line)
                    if lower > upper or (
                        start_line is not None and not lower <= start_line <= upper
                    ):
                        continue
                    page_text = " ".join(lines[max(0, lower - start - 1):upper - start])
                    matches = visible_terms[rank].intersection(re.findall(r"\w+", page_text.lower()))
                    score = math.fsum(1 / (1 + word_pages[word]) for word in matches)
                    choice = (rank, -score, lower)
                    if page not in pages or choice < pages[page]:
                        pages[page] = choice
        if not pages or start_line is None:
            for rank, item in enumerate(evidence):
                if start_line is not None and not item.start_line <= start_line <= item.end_line:
                    continue
                locator = re.match(r"^page:(\d+)(?:$|:|/)", str(item.locator or ""))
                if locator:
                    pages.setdefault(int(locator[1]), (rank, 0, item.start_line))
        result = {"pages": [
            {"page": page, "start_line": start}
            for page, (_, _, start) in sorted(pages.items(), key=lambda entry: entry[1])
        ]}
        if start_line is None and extraction is not None and extraction["inventory"]:
            inventory = json.loads(extraction["inventory"])
            page_count = inventory.get("count")
            if (inventory.get("status") == "measured" and inventory.get("kind") == "pdf"
                    and inventory.get("source_sha256") == first.version
                    and type(page_count) is int and 1 <= page_count <= 10000):
                scope = {"source_pages": page_count}
                if located_text_pages and max(located_text_pages) <= page_count:
                    boundaries = [0, *sorted(located_text_pages), page_count + 1]
                    gaps = [[left + 1, right - 1] for left, right in zip(boundaries, boundaries[1:])
                            if right > left + 1]
                    scope.update(
                        pages_without_located_indexed_text=page_count - len(located_text_pages),
                        unlocated_text_page_ranges=gaps[:16],
                        omitted_ranges=max(0, len(gaps) - 16),
                    )
                result["text_scope"] = scope
        return result

    def indexed_chunks(self, source_id, path, info, limit=4000):
        """Current extracted chunks of one file for literal scanning; caller holds lock.

        Returns None when the file has no extracted text or its catalog signature
        no longer matches the live file. Metadata-only rows are not content.
        Callers must validate any chunk before selecting it as evidence.
        """
        row = self.store.db.execute(
            "SELECT d.id, f.metadata, et.extractor FROM documents d "
            "JOIN file_catalog f ON f.id=d.id "
            "LEFT JOIN extracted_text et ON et.document_id=d.id "
            "WHERE d.source_id=? AND d.path=?",
            (source_id, str(path)),
        ).fetchone()
        if (
            row is None
            or row["extractor"] in (None, "builtin.metadata")
            or tuple(json.loads(row["metadata"])["signature"]) != identity(info)
        ):
            return None
        evidence = [
            Evidence(**dict(record))
            for record in self.store.db.execute(
                "SELECT c.id, d.source_id, c.document_id, d.version, d.path, c.start_line, c.end_line, c.text, c.locator FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.id=? ORDER BY c.start_line, c.rowid LIMIT ?",
                (row["id"], limit),
            )
        ]
        result = []
        for item in evidence:
            producer = self.observation_memory.provenance(item)
            if producer is None or not producer["query_agnostic"]:
                continue
            result.append(replace(item, certifies=self.certification_for(
                item, producer["extractor"])))
        return result

    def native_units(self, source_id: str, path: str = ".", limit: int = 4000):
        """Return live-valid structured extraction units for one permitted file."""
        if type(limit) is not int or not 1 <= limit <= 4000:
            raise FileMemError("Native unit limit must be 1–4000.", "invalid_input", 2)
        with self.lock:
            source = self._source(source_id)
            root = Path(source["root"])
            candidate = absolute(root / path) if root.is_dir() else root
            if (not root.is_dir() and path != ".") or not self._allowed(candidate, source):
                raise FileMemError("Document path is outside permitted scope.", "permission_denied", 4)
            info = safe_stat(candidate)
            if info is None or not os.access(candidate, os.R_OK, effective_ids=True):
                raise FileMemError("Document is unavailable.", "stale_evidence", 4)
            row = self.store.db.execute(
                "SELECT d.id, d.version, d.path, f.metadata FROM documents d "
                "JOIN file_catalog f ON f.id=d.id WHERE d.source_id=? AND d.path=?",
                (source_id, str(candidate)),
            ).fetchone()
            if row is None or tuple(json.loads(row["metadata"])["signature"]) != identity(info):
                raise FileMemError("Indexed document is stale; reindex before reading.", "stale_evidence", 4)
            rows = self.store.db.execute(
                "SELECT eu.*, d.source_id, d.path FROM evidence_units eu "
                "JOIN documents d ON d.id=eu.document_id WHERE eu.document_id=? "
                "ORDER BY eu.ordinal LIMIT ?",
                (row["id"], limit),
            )
            return [
                EvidenceUnit(
                    id=item["id"],
                    source_id=item["source_id"],
                    document_id=item["document_id"],
                    version=item["version"],
                    path=item["path"],
                    locator_kind=item["locator_kind"],
                    locator=item["locator"],
                    text=item["text"],
                    fields=json.loads(item["fields"]),
                    extractor=item["extractor"],
                    extractor_version=item["extractor_version"],
                    warnings=tuple(json.loads(item["warnings"])),
                )
                for item in rows
            ]

    def reusable_observation_manifest(self, source_id, path, representation,
                                      query_hash=None, producer=None,
                                      processing_fingerprint=None):
        """Return a complete, current perception receipt suitable for reuse.

        This is deliberately a receipt lookup, not an authorization bypass: the
        caller still needs its normal source/path grant before using child
        observations.  Stale versions and partial/error manifests are excluded
        so a restart cannot silently reuse incomplete perception.
        """
        if not isinstance(representation, str) or not representation:
            return None
        source = self._source(source_id)
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = Path(source["root"]) / resolved
        resolved = absolute(resolved)
        if not self._allowed(resolved, source) or not resolved.exists() or not resolved.is_file():
            return None
        version = self._content_hash(resolved)
        with self.lock:
            if not self._path_metadata_current(source_id, resolved):
                return None
            rows = self.store.db.execute(
                "SELECT id,status,coverage,warnings,source_version FROM observation_manifests "
                "WHERE source_id=? AND path=? AND source_version=? AND representation=? "
                "AND query_hash IS ? ORDER BY created_at DESC LIMIT 32",
                (source_id, str(resolved), version, representation, query_hash),
            ).fetchall()
        for row in rows:
            if row["status"] != "ok":
                continue
            try:
                coverage = json.loads(row["coverage"] or "{}")
                warnings = json.loads(row["warnings"] or "[]")
            except (TypeError, ValueError):
                continue
            if not isinstance(coverage, dict):
                continue
            binding = coverage.get("source_metadata_binding")
            if binding is not None and (not isinstance(binding, dict)
                    or binding.get("source_metadata_match") != "matched"
                    or not self._source_metadata_current(binding)):
                continue
            if str(coverage.get("producer") or "").startswith("builtin.asr.portable"):
                try:
                    with self.lock:
                        for evidence_id in coverage.get("observation_ids", []):
                            self._validate_metadata_binding(Evidence(
                                evidence_id, source_id, "", version, str(resolved), 1, 1, ""))
                except FileMemError:
                    continue
            if producer is not None and coverage.get("producer") != producer:
                continue
            if (processing_fingerprint is not None
                    and coverage.get("processing_fingerprint") != processing_fingerprint):
                continue
            return {"id": row["id"], "status": row["status"],
                    "source_version": row["source_version"],
                    "representation": representation,
                    "query_hash": query_hash, "coverage": coverage,
                    "warnings": warnings}
        return None

    def reusable_observation_units(self, manifest):
        """Load the bounded child units named by a reusable manifest."""
        if not isinstance(manifest, dict) or manifest.get("status") != "ok":
            return []
        coverage = manifest.get("coverage")
        if not isinstance(coverage, dict):
            return []
        binding = coverage.get("source_metadata_binding")
        if binding is not None and (not isinstance(binding, dict)
                or binding.get("source_metadata_match") != "matched"
                or not self._source_metadata_current(binding)):
            return []
        ids = coverage.get("observation_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids):
            return []
        with self.lock:
            rows = self.store.db.execute(
                "SELECT c.id,c.locator,c.text,c.document_id,c.start_line,c.end_line,"
                "d.source_id,d.path,d.version FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id IN (%s)"
                % ",".join("?" for _ in ids), ids
            ).fetchall()
            try:
                self._validate_evidence_batch([Evidence(**dict(row)) for row in rows])
            except FileMemError:
                return []
        by_id = {row["id"]: {key: row[key] for key in ("id", "locator", "text")} for row in rows}
        # Missing children indicate an incomplete/corrupt receipt; fail closed.
        if len(by_id) != len(ids):
            return []
        ordered_receipts = [
            row for row in (manifest.get("coverage") or {}).get("units", [])
            if isinstance(row, dict) and isinstance(row.get("evidence_id"), str)
        ]
        unit_index = {row["evidence_id"]: row for row in ordered_receipts}
        ordered_ids = [row["evidence_id"] for row in ordered_receipts]
        if len(ordered_ids) == len(ids) and set(ordered_ids) == set(ids):
            ids = ordered_ids
        elif not ordered_receipts:
            # Older manifests stored child IDs in hash order. Recover temporal
            # or page order when the native locators make it unambiguous.
            locator_values = [by_id[item]["locator"] or "" for item in ids]
            patterns = (
                re.compile(r"^(?:time|segment):([0-9]+(?:\.[0-9]+)?)-"),
                re.compile(r"^page:([0-9]+)\b"),
                re.compile(r"^video:([0-9]+(?:\.[0-9]+)?)s$"),
            )
            for pattern in patterns:
                matches = [pattern.match(value) for value in locator_values]
                if all(matches):
                    ids = [
                        item for _, item in sorted(
                            (float(match.group(1)), item)
                            for match, item in zip(matches, ids)
                        )
                    ]
                    break
        units = []
        for item in ids:
            unit = dict(by_id[item])
            receipt = unit_index.get(item, {})
            for key in ("page", "visual_markers"):
                if key in receipt:
                    unit[key] = receipt[key]
            units.append(unit)
        return units

    def _content_hash(self, path):
        """Content digest, reused only while the file's full stat identity holds.

        The identity includes device, inode, size, mtime_ns and ctime_ns; any
        write changes ctime, so an unchanged identity of a settled file means
        unchanged bytes.
        Access and permission checks never use this cache and stay live.
        """
        try:
            before = identity(safe_stat(Path(path)))
        except (OSError, UnicodeError):
            return self._content_hash_uncached(path)
        cache = self.__dict__.setdefault("_digest_cache", {})
        key = str(path)
        cached = cache.get(key)
        if cached is not None and cached[0] == before:
            return cached[1]
        digest = self._content_hash_uncached(path)
        try:
            # Like git's racy-clean rule: a file changed within the timestamp
            # granularity could be rewritten without a visible ctime change,
            # so only settled files (ctime older than two seconds) are cached.
            settled = time.time_ns() - before[6] > 2_000_000_000
            if settled and identity(safe_stat(Path(path))) == before:
                if len(cache) >= 8192:
                    cache.clear()
                cache[key] = (before, digest)
        except (OSError, UnicodeError):
            pass
        return digest

    def _content_hash_uncached(self, path):
        suffix = self._extraction_kind(path)
        if suffix in AUDIO_SUFFIXES:
            return hash_file(path, max_bytes=MAX_AUDIO_BYTES)
        if suffix in IMAGE_SUFFIXES:
            return hash_file(path, max_bytes=MAX_IMAGE_BYTES)
        if suffix == ".pdf":
            return hash_file(path, max_bytes=MAX_PDF_BYTES)
        if suffix in VIDEO_SUFFIXES:
            return media_signature(path)
        if suffix.lstrip(".") in CAPABILITIES:
            return hash_file(
                path, max_bytes=CAPABILITIES[suffix.lstrip(".")].max_input_bytes
            )
        if not supports(path):
            return self._signature_version(path)
        return hashlib.sha256(read_bytes(path)).hexdigest()
