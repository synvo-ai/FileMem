"""Evidence seen in this run, its citation labels and its freshness."""

from pathlib import Path

from filemem.agent.evidence.file_stamp import stamp
from filemem.agent.limits import MAX_AGENT_LINEAGE_ITEMS
from filemem.agent.service import RunService
from filemem.claims.ledger import canonical_evidence, locus
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import safe_stat


def is_content(item):
    """Whether an evidence item covers lines of a file, rather than its metadata."""
    return item.start_line >= 1 and item.end_line >= item.start_line


class EvidenceLedger(RunService):
    """Evidence seen in this run, its citation labels and its freshness."""

    def record(self, items):
        validated = {}
        for item in items:
            self.run.app._validate_evidence(item, validated=validated)
            self.run.lineage[item.id] = item
            self.run.stamps[item.id] = stamp(item.path)
        if len(self.run.lineage) > MAX_AGENT_LINEAGE_ITEMS:
            raise FileMemError(
                "Agent evidence-lineage budget exhausted.", "budget_exhausted", 1
            )

    def supersede_path(self, source_id, path, current_version, *, stale_ids=None):
        """Retire stale R1 evidence after a file is promoted to a new version.

        Metadata placeholders use a stat-derived version while a durable
        observation is keyed by the live content hash. Promotion may replace
        the old chunks, so retaining their lineage or cached result would make
        the next live check fail (or let a result ref resurrect invalid text).
        Keep labels reserved and require fresh retrieval for this path.
        """
        resolved = str(Path(path))
        # Retrieval records every observed candidate as influential lineage,
        # including candidates omitted from the selected context. Promotion
        # replaces metadata placeholder chunks for those candidates too. Their
        # old representation must not survive merely because it had no label.
        # The newly persisted observation already pins this same live source
        # by content hash; unrelated candidate/source dependencies stay intact.
        candidates = [*self.run.lineage.items(), *self.run.evidence.items()]
        stale_ids = stale_ids if stale_ids is not None else {
            item_id for item_id, item in candidates
            if item.source_id == source_id
            and str(Path(item.path)) == resolved
            and item.version != current_version
            and item_id not in self.run.filesystem_evidence
        }
        if not stale_ids:
            return []

        self.run.filesystem.observe(self.run.app._source(source_id), Path(resolved), safe_stat(Path(resolved)))
        stale_labels = {self.run.labels[item_id] for item_id in stale_ids if item_id in self.run.labels}
        for item_id in stale_ids:
            self.run.evidence.pop(item_id, None)
            self.run.lineage.pop(item_id, None)
            self.run.stamps.pop(item_id, None)
            self.run.observations.pop(item_id, None)
            self.run.observation_stamps.pop(item_id, None)
            self.run.observation_evidence.discard(item_id)
            self.run.observation_extractors.pop(item_id, None)
            self.run.observation_identities.pop(item_id, None)
            self.run.observation_query_hashes.pop(item_id, None)
            # Deliberately retain self.labels[item_id]: a retired citation
            # number must never be reassigned to a different evidence item.

        for obligation in self.run.obligations:
            fields_changed = False
            for field in ("support_labels", "counterevidence_labels"):
                values = obligation.get(field, [])
                filtered = [label for label in values if label not in stale_labels]
                if filtered != values:
                    obligation[field] = filtered
                    fields_changed = True
            if fields_changed:
                obligation.update(status="open", support_quote=None)
                gap = "Earlier evidence for this file was superseded; retrieve current evidence."
                if gap not in obligation.get("gaps", []):
                    obligation.setdefault("gaps", []).append(gap)

        for record in self.run.results.values():
            if not isinstance(record, dict) or not stale_ids.intersection(
                record.get("evidence_ids", [])
            ):
                continue
            # Discard the whole mixed result: it may contain copied source text
            # in nested fields even when only one citation became stale.
            record.update(
                payload={
                    "superseded": True,
                    "message": (
                        "This stored result included evidence replaced by a newer "
                        "observation. Re-run the relevant read/search and use current evidence."
                    ),
                },
                evidence=[], evidence_ids=[], filesystem_ids=[],
                observation_ids=[], observation_extractors={},
                superseded=True,
            )

        self.run.verify_results.clear()
        self.run.claim_gate.cache.clear()
        self.run.claim_gate.hint_cache.clear()
        self.run.claim_gate.correction_hints = []
        self.run.claim_gate.result = None
        self.run.claim_gate.support_evidence_ids = [
            item_id for item_id in self.run.claim_gate.support_evidence_ids
            if item_id not in stale_ids
        ]
        self.run.claim_gate.escalated_evidence_ids = [
            item_id for item_id in self.run.claim_gate.escalated_evidence_ids
            if item_id not in stale_ids
        ]
        relative = None
        try:
            relative = Path(resolved).relative_to(
                Path(self.run.app._source(source_id)["root"])
            ).as_posix()
        except (FileMemError, ValueError):
            pass
        self.run._superseded_evidence_events.append({
            "source_id": source_id,
            "path": relative,
            "count": len(stale_ids),
        })
        return sorted(stale_ids)

    def freshness_notice(self, start_index):
        events = self.run._superseded_evidence_events[start_index:]
        if not events:
            return None
        del self.run._superseded_evidence_events[start_index:]
        paths = sorted({event["path"] for event in events if event.get("path")})
        count = sum(event["count"] for event in events)
        path_text = ", ".join(paths) if paths else "the promoted source file"
        return {
            "superseded_items": count,
            "paths": paths,
            "instruction": (
                f"Earlier evidence for {path_text} was superseded by the current "
                "promoted observation. Do not cite old labels or reopen prior result "
                "refs for that file; use the current evidence in this response and "
                "re-search if more is needed. Evidence from other files remains available."
            ),
        }

    def _relative(self, item):
        try:
            return Path(item.path).relative_to(
                Path(self.run.app._source(item.source_id)["root"])
            ).as_posix()
        except (FileMemError, ValueError):
            return None

    def content_labels(self):
        """Citation labels of evidence that holds file content, not only metadata."""
        return {self.run.labels[item.id] for item in self.run.evidence.values() if is_content(item)}

    def inspected_files(self):
        """(source, path) of every file with content evidence in this run."""
        return {
            (item.source_id, self._relative(item))
            for item in self.run.evidence.values() if is_content(item)
        }

    def cited_files(self, citations):
        """(source, path) of every file behind the given citation labels."""
        return {
            (item.source_id, relative) for item in self.run.evidence.values()
            if self.run.labels.get(item.id) in citations
            and (relative := self._relative(item))
        }

    def wire_evidence(self, item):
        # Only source-relative paths reach the model, never absolute ones.
        item = canonical_evidence(self.run, item)
        citable = is_content(item)
        if self.run.claim_gate.enabled and item.start_line == item.end_line == 0:
            citable = bool(set(item.certifies) & {"META", "EXIST", "LOCATE"})
        if item.id in self.run.observation_evidence:
            extractor = self.run.observation_extractors.get(item.id, "")
            kind = (
                "audio_observation"
                if extractor.startswith(("builtin.asr.", "builtin.vad."))
                else "image_observation"
            )
        elif is_content(item):
            kind = "file_content"
        else:
            kind = "filesystem_metadata"
        if item.id not in self.run.memory_observations:
            self.run.memory_observations[item.id] = self.run.app.observation_memory.capture(item)
        return {
            "evidence_id": item.id,
            "source_id": item.source_id,
            "path": self.run._relative(item),
            "citation": f"[{self.run.labels[item.id]}]" if citable else None,
            "kind": kind,
            "citable": citable,
            "start_line": item.start_line,
            "end_line": item.end_line,
            "locator": item.locator,
            "locus": locus(item),
            "observation": self.run.memory_observations[item.id],
            "certifies": list(item.certifies),
            "text": item.text,
        }

    def select(self, items):
        # Search may surface overlapping chunks from repeated queries. Count
        # only distinct evidence units, and allow planned multi-file profiling
        # runs to retain a larger but still bounded candidate bundle.
        evidence_limit = min(
            256,
            64 + max(0, getattr(self.run, "calls", 0) - 4) * 8,
        )
        novel_ids = {item.id for item in items} - self.run.evidence.keys()
        # Durable media registration may exceed the working selection cap.
        # Reopening existing identities adds no evidence slot; new identities
        # still obey the unchanged cap, including in an already full run.
        if novel_ids and len(self.run.evidence) + len(novel_ids) > evidence_limit:
            self.run.coverage_budget_exhausted = True
            raise FileMemError(
                f"Selected-evidence budget is full ({evidence_limit} units for this run); this result was not added. "
                "Answer from evidence already read and state what remains unchecked.",
                "evidence_budget_full",
                1,
            )
        for item in items:
            self.run.labels.setdefault(item.id, len(self.run.labels) + 1)
            self.run.evidence[item.id] = item
        self.run.tracing.event("retrieve", "completed", "select", evidence=len(self.run.evidence))
