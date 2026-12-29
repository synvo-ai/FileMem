"""Storing tool results and delivering them, whole or in pages."""

import copy
import hashlib
from dataclasses import asdict
from pathlib import Path

from filemem.agent.planning import task_control
from filemem.agent.evidence.result_progress import READ_ACTIONS
from filemem.agent.evidence.result_views import summarize_audio
from filemem.agent.evidence.file_stamp import stamp
from filemem.agent.limits import APPLICATION_RECEIPT_KEYS
from filemem.agent.service import RunService
from filemem.claims.ledger import canonical_evidence
from filemem.errors import FileMemError
from filemem.knowledge.policy.contracts import Evidence
from filemem.core.result_objects import validate_results
from filemem.core.result_pages import page as result_page, serialize as serialize_result


_MAX_DELIVERED_BYTES = 100000


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dicts_in(value):
    """Yield every dict inside a result, outer ones first."""
    if isinstance(value, dict):
        yield value
        value = value.values()
    elif not isinstance(value, list):
        return
    for child in value:
        yield from _dicts_in(child)


class ToolResults(RunService):
    """Storing tool results and delivering them, whole or in pages."""

    def check_capacity(self, *, executed):
        if len(self.run.results) >= 100:
            raise FileMemError(
                "Session result storage is full (100 results). "
                + ("This result was not delivered or stored. " if executed else
                   "This tool was not executed. ")
                + "Use read_result to reopen existing refs or finish supported findings "
                "with explicit gaps. Do not repeat the request; start a new chat for more storage.",
                "result_storage_full", 1,
                details={"limit": "result_objects", "maximum": 100, "executed": executed},
            )

    def remember(self, name, result, args=None, *, exact_file=False):
        """Store a result under a new reference and return what the model sees."""
        progress = self.run.result_progress
        if name == "grep" and exact_file:
            progress.note_empty_grep(result, args)
        elif name == "parse_document":
            progress.note_document(result)
        elif name == "transcribe_audio" and isinstance(args, dict):
            result = self._limit_transcript(result, args)
        self.check_capacity(executed=True)
        ids, content_ids = self._evidence_in(result)
        is_read = name in READ_ACTIONS and bool(ids) and isinstance(result, dict)
        if is_read:
            result = {**result, "read_evidence_progress": progress.describe_read(ids)}
        ref = f"r{len(self.run.results) + 1:04d}"
        record = self._record(name, result, ids)
        stored = {**self.run.results, ref: record}
        validate_results(stored)
        progress.note_recovery(name, content_ids)
        self.run.results = stored
        delivered = self._omit_delivered_text(result) if name == "grep" else result
        if is_read:
            progress.note_read(ids)
        if len(serialize_result(delivered).encode()) > _MAX_DELIVERED_BYTES:
            paged = result_page(result, self.run.session or self.run.id, ref)
            delivered = self._paged_result(record, paged)
            task_control.record_result_page(self.run, ref, paged)
            return {**delivered, "context_truncated": True}
        self._note_delivered_text(delivered, ref)
        return {**delivered, "result_ref": ref}

    def _limit_transcript(self, result, args):
        source, resolved, info = self.run.filesystem.resolve(args)
        # The file stays an input of the answer even if the short view has no
        # room for any unit of its transcript.
        self.run.filesystem.observe(source, resolved, info)
        result = self.run.result_progress.note_transcript(result, source["id"], resolved)
        relative = Path(resolved).relative_to(Path(source["root"])).as_posix()
        return summarize_audio(result, {"source_id": source["id"], "path": relative})

    def _evidence_in(self, result):
        """Return the evidence ids in a result, and those that carry content."""
        ids, content_ids = set(), set()
        for value in _dicts_in(result):
            evidence_id = value.get("evidence_id")
            if evidence_id not in self.run.evidence:
                continue
            ids.add(evidence_id)
            if (value.get("citable") is True and value.get("kind") != "filesystem_metadata"
                    and not self.run.pdf_pages.metadata_only_read(
                        {"evidence": [self.run.evidence[evidence_id]]})):
                content_ids.add(evidence_id)
        return ids, content_ids

    def _record(self, name, result, ids):
        observed = sorted(ids & self.run.observation_evidence)
        return {
            "tool": name,
            "payload": copy.deepcopy(result),
            "evidence": [asdict(self.run.evidence[item_id]) for item_id in sorted(ids)],
            "evidence_ids": sorted(ids),
            "filesystem_ids": sorted(ids & self.run.filesystem_evidence),
            "observation_ids": observed,
            "observation_extractors": {
                item_id: self.run.observation_extractors[item_id] for item_id in observed
                if item_id in self.run.observation_extractors
            },
        }

    def _omit_delivered_text(self, result):
        """Replace passages that an earlier result already delivered by its reference."""
        matches = result.get("matches") if isinstance(result, dict) else None
        if not isinstance(matches, list):
            return result
        shortened = []
        for match in matches:
            if isinstance(match, dict):
                evidence_id, text = match.get("evidence_id"), match.get("text")
                if isinstance(evidence_id, str) and isinstance(text, str):
                    ref = self.run._delivered_evidence_text_refs.get((evidence_id, _digest(text)))
                    if ref is not None:
                        match = {key: value for key, value in match.items() if key != "text"}
                        match.update(text_omitted_duplicate=True, text_ref=ref)
            shortened.append(match)
        return {**result, "matches": shortened}

    def _note_delivered_text(self, delivered, ref):
        """Remember which complete passages the model has seen, and where."""
        for value in _dicts_in(delivered):
            evidence_id, text = value.get("evidence_id"), value.get("text")
            item = self.run.evidence.get(evidence_id) if isinstance(evidence_id, str) else None
            if item is not None and isinstance(text, str) and text == item.text:
                self.run._delivered_evidence_text_refs.setdefault((evidence_id, _digest(text)), ref)

    def read(self, ref, cursor=None, limit=4000):
        if not ref:
            return {
                "results": [
                    {"ref": key, "tool": item["tool"]}
                    for key, item in self.run.results.items()
                ]
            }
        record = self.run.results.get(ref)
        if record is None:
            raise FileMemError(
                "Result ref unavailable in this session; list results or read fresh evidence.",
                "invalid_tool",
                2,
            )
        if cursor is not None and (ref, cursor) in self.run.exhausted_result_cursors:
            raise FileMemError(
                "This cursor already returned its final fragment (`has_more=false`, "
                "`next_cursor=null`). Do not vary the page size or reuse it. Continue "
                "from the earlier result; if compaction removed the fragment, reopen "
                "the ref without a cursor.",
                "no_progress",
                1,
            )
        paged = result_page(
            record["payload"], self.run.session or self.run.id, ref, cursor, limit
        )
        if (
            cursor is not None
            and isinstance(paged, dict)
            and paged.get("has_more") is False
        ):
            self.run.exhausted_result_cursors.add((ref, cursor))
        evidence_ids = record.get("evidence_ids", [])
        if evidence_ids and all(item_id in self.run.evidence for item_id in evidence_ids):
            items = [self.run.evidence[item_id] for item_id in evidence_ids]
        else:
            try:
                items = [Evidence(**raw) for raw in record["evidence"]]
            except (KeyError, TypeError, ValueError) as exc:
                raise FileMemError(
                    "Stored result evidence is incomplete or incompatible; read fresh evidence. "
                    "Do not infer missing content from this result.",
                    "result_unavailable", 1,
                ) from exc
        observation_ids = set(record.get("observation_ids", []))
        self.run.app._validate_evidence_batch(
            [
                item
                for item in items
                if item.id not in record["filesystem_ids"]
                and item.id not in observation_ids
            ]
        )
        self.run.ledger.select(items)
        for item in items:
            if item.id in record["filesystem_ids"]:
                self.run.filesystem_evidence.add(item.id)
            if item.id in observation_ids:
                self.run.observation_evidence.add(item.id)
                self.run.observations[item.id] = item
                extractor = record.get("observation_extractors", {}).get(item.id)
                if extractor:
                    self.run.observation_extractors[item.id] = extractor
                self.run.observation_stamps[item.id] = stamp(item.path)

        if paged is not None:
            return self._paged_result(record, paged)

        def relabel(value):
            if isinstance(value, dict):
                if value.get("evidence_id") in self.run.evidence:
                    return {
                        **value,
                        **self.run.ledger.wire_evidence(self.run.evidence[value["evidence_id"]]),
                    }
                return {key: relabel(child) for key, child in value.items()}
            if isinstance(value, list):
                return [relabel(child) for child in value]
            return value

        return {"result_ref": ref, "result": relabel(record["payload"])}

    @staticmethod
    def application_receipts(payload):
        """Application-computed receipts kept visible through paging and compaction.

        A per-page count ledger or visual page sweep is small and computed by
        the application, but it sits after the bulky observations; paging a
        large result or compacting it to a 500-character preview used to hide
        it, so the model could not see the count total it had paid for.
        """
        if not isinstance(payload, dict):
            return {}
        return {key: copy.deepcopy(payload[key]) for key in APPLICATION_RECEIPT_KEYS
                if isinstance(payload.get(key), dict)}

    def _paged_result(self, record, paged):
        """Build a delivery view only; callers own live checks and selection."""
        page_navigation = None
        if (isinstance(paged, dict) and paged.get("format") == "json-fragment"
                and isinstance(paged.get("result_ref"), str)
                and type(paged.get("offset")) is int):
            ref = paged["result_ref"]
            offset = paged["offset"]
            observed = task_control.observed_page_offsets(self.run, ref)
            reopened = offset in observed
            page_navigation = {
                "observed_offsets": sorted({*observed, offset}),
                "reopened_offset": reopened,
            }
            if reopened:
                page_navigation["notice"] = (
                    "This page start was already delivered in the current run and does not "
                    "advance pagination. Reopen it only to recover a specific detail that "
                    "is no longer available in the current context."
                )
            elif observed:
                page_navigation["notice"] = (
                    "Previously delivered page starts for this result are listed here. "
                    "Continue with the exact next_cursor when more result coverage is needed."
                )
        return {
            **paged,
            **({"page_navigation": page_navigation} if page_navigation is not None else {}),
            **self.application_receipts(record["payload"]),
            "source_coverage": {
                key: record["payload"][key]
                for key in (
                    "coverage",
                    "truncated",
                    "line_truncated",
                    "skipped_files",
                    "omitted",
                    "offset",
                    "next_offset",
                    "next_line",
                    "total_lines",
                    "truncation_reasons",
                    "scan_complete",
                    "warnings",
                    "document_status",
                    "pdf_navigation",
                    "argument_notice",
                    "storage_truncated",
                    "_stored_fields_omitted",
                )
                if key in record["payload"]
            },
            "citation_bindings": [
                {
                    "evidence_id": raw["id"],
                    "citation": f"[{self.run.labels[raw['id']]}]",
                    "start_line": raw["start_line"],
                    "end_line": raw["end_line"],
                    "locator": raw.get("locator") or (
                        "metadata" if raw["start_line"] == raw["end_line"] == 0 else None
                    ),
                }
                for raw in record["evidence"]
                if (raw["start_line"] >= 1 and raw["end_line"] >= raw["start_line"])
                or (
                    self.run.claim_gate.enabled
                    and raw["start_line"] == raw["end_line"] == 0
                    and set(canonical_evidence(self.run, self.run.evidence[raw["id"]]).certifies)
                    & {"META", "EXIST", "LOCATE"}
                )
            ],
            "coverage": "Page of a bounded stored tool result, not the whole source. Fragments may split JSON tokens; concatenate content in offset order. Citation bindings apply only to claims supported by content you read.",
        }
