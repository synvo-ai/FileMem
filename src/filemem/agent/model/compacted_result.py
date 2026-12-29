"""Short stand-ins for tool results that no longer fit into the context."""

import json

from filemem.agent.service import RunService
from filemem.knowledge.evidence.query_preview import (
    compact_audio_observations,
    compact_document_reads,
    compact_source_spans,
)

_READ_TOOLS = {"read", "read_document", "read_documents", "read_file", "read_evidence"}
_PREVIEW_CHARS = 500
_MAX_DOCUMENTS = 12
_MAX_OBLIGATION_BYTES = 4096
# Facts about coverage and paging that a stand-in keeps unchanged.
_KEPT_FIELDS = (
    "coverage", "truncated", "source_coverage", "offset", "next_cursor", "format", "total_chars",
    "has_more", "next_offset", "truncation_reasons", "scan_complete", "warnings",
    "storage_truncated", "context_truncated", "read_evidence_progress", "result_page",
    "page_navigation", "pdf_navigation", "literal_match_candidates", "continuation",
)


def _list(value):
    return value if isinstance(value, list) else []


class CompactedResult(RunService):
    """Short stand-ins for tool results that no longer fit into the context.

    A stand-in keeps the result reference, paging state, coverage, and the
    excerpts most relevant to the question, so the model can reopen the full
    result instead of repeating the work.
    """

    def summarize(self, content, observed_pages):
        """Return the stand-in for one tool message, or None if it must stay."""
        try:
            observation = json.loads(content)
        except (ValueError, TypeError):
            return None
        # A stand-in is not shortened again: that would lose its excerpts.
        if not isinstance(observation, dict) or observation.get("compacted") is True:
            return None
        ref = observation.get("result_ref")
        record = self.run.results.get(ref) if isinstance(ref, str) else None
        if record is None:
            return None
        page = self._result_page(observation, observed_pages)
        summary = {
            "compacted": True,
            "result_ref": ref,
            "tool": record["tool"],
            "preview": content[:_PREVIEW_CHARS],
            "notice": self._page_notice(page) if page else self._preview_notice(observation),
        }
        if page:
            summary["result_page"] = page
        summary.update(self.run.tool_results.application_receipts(record.get("payload")))
        # Excerpts may only come from sources that the stored result is bound to.
        versions = {
            item["id"]: item.get("version") for item in record.get("evidence", [])
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        if record["tool"] in _READ_TOOLS:
            summary.update(self._source_excerpts(observation, versions))
        summary.update(self._audio_excerpts(observation, versions))
        summary.update({key: observation[key] for key in _KEPT_FIELDS if key in observation})
        if isinstance(summary.get("literal_match_candidates"), list):
            summary["literal_match_candidates"] = summary["literal_match_candidates"][:6]
        return summary

    @staticmethod
    def _result_page(observation, observed_pages):
        """Describe the page of a stored result that this message delivered, if any."""
        previous = observation.get("result_page")
        page = observation if observation.get("format") == "json-fragment" else previous
        if not isinstance(page, dict):
            return None
        ref, offset = page.get("result_ref"), page.get("offset")
        if not isinstance(ref, str) or type(offset) is not int or offset < 0:
            return None
        earlier = _list(previous.get("observed_offsets")) if isinstance(previous, dict) else []
        return {
            "result_ref": ref,
            "offset": offset,
            "total_chars": page.get("total_chars"),
            "has_more": page.get("has_more"),
            "next_cursor": page.get("next_cursor"),
            "observed_offsets": sorted({offset, *observed_pages.get(ref, ()), *earlier}),
        }

    @staticmethod
    def _page_notice(page):
        notice = (
            "This stored-result page was delivered earlier and is now compacted. "
            f"Observed page offsets for this ref: {page['observed_offsets']}."
        )
        if page["has_more"] is True and isinstance(page["next_cursor"], str):
            notice += (
                f" To continue, use the exact next_cursor {page['next_cursor']}; do not "
                "restart at offset 0 merely to advance pagination. Reopen an "
                "earlier page only when a specific detail is needed after compaction."
            )
        elif page["has_more"] is False:
            notice += (
                " This fragment has has_more=false, so it has no following page. "
                "Reopen a prior page only to recover a specific detail lost to "
                "compaction; do not restart the result to continue pagination."
            )
        return notice

    @staticmethod
    def _preview_notice(observation):
        cursor = observation.get("next_cursor")
        if isinstance(cursor, str):
            return (
                "Incomplete preview of an earlier result. If this result exposed a "
                f"continuation cursor, use that exact value ({cursor}); do not invent "
                "a cursor. Reopen with the result ref and no cursor only to recover "
                "the first fragment. Original source/tool coverage limits still apply."
            )
        return (
            "Incomplete preview of an earlier result. No continuation cursor was "
            "returned for this result. If details are needed, reopen it with the "
            "result ref and no cursor; do not invent a cursor. Original source/tool "
            "coverage limits still apply."
        )

    def _source_excerpts(self, observation, versions):
        """Keep the passages of a read that matter for the question and the plan."""
        question = str(observation.get("question") or self.run.question)
        documents = observation.get("documents")
        if isinstance(documents, list):
            rows = [row for document in documents[:_MAX_DOCUMENTS] if isinstance(document, dict)
                    for row in _list(document.get("evidence"))]
            excerpts = {"batch_read_preview": compact_document_reads(question, documents, versions)}
        else:
            rows, excerpts = _list(observation.get("evidence")), {}
        rows = [row for row in rows if isinstance(row, dict)
                and isinstance(row.get("evidence_id"), str) and versions.get(row["evidence_id"])]
        if not isinstance(documents, list):
            spans = compact_source_spans(question, rows, versions)
            if spans:
                excerpts["source_support_spans"] = spans
                excerpts["support_notice"] = (
                    "Verbatim excerpts from selected source units with current-turn "
                    "citations; these do not establish complete file or task coverage. "
                    "Reopen result_ref for the full source result."
                )
        planned = self._planned_excerpts(rows)
        if planned:
            excerpts["obligation_support"] = planned
        return excerpts

    def _audio_excerpts(self, observation, versions):
        """Keep speech observations that this message delivered.

        They are observations, never verbatim source text, and are rebuilt from
        the stored units rather than from the message.
        """
        rows = []
        for row in _list(observation.get("evidence")):
            evidence_id = row.get("evidence_id") if isinstance(row, dict) else None
            if (isinstance(evidence_id, str) and evidence_id in versions
                    and evidence_id in self.run.evidence
                    and evidence_id in self.run.observation_evidence):
                stored = self.run.ledger.wire_evidence(self.run.evidence[evidence_id])
                if stored["kind"] == "audio_observation":
                    rows.append(stored)
        spans = compact_audio_observations(self.run.question, rows, versions)
        if not spans:
            return {}
        return {
            "audio_observation_spans": spans,
            "audio_observation_notice": (
                "Partial excerpts of audio observations, not source-verbatim text or "
                "verified speech. Producer, resolution, locus and certification are "
                "unchanged. Reopen result_ref for omitted observations and coverage."
            ),
        }

    def _planned_excerpts(self, rows):
        """Keep passages that the plan links to its obligations.

        The plan and its links come from the model. Matching them to a current
        read keeps the thread of the work; it does not prove that a passage
        supports the claim.
        """
        rows = [row for row in rows if row["evidence_id"] in self.run.evidence
                and row["evidence_id"] in self.run.labels]
        if not self.run.obligations or not rows:
            return None
        items = []
        for obligation in sorted(
                self.run.obligations, key=lambda item: item.get("status") == "satisfied"):
            links = self._linked_excerpts(obligation, rows)
            if links:
                items.append({
                    "id": str(obligation.get("id") or "")[:64],
                    "claim": str(obligation.get("claim") or "")[:180],
                    "status": str(obligation.get("status") or "open")[:24],
                    "gaps": [str(gap)[:100] for gap in obligation.get("gaps", [])[:2]],
                    "evidence": links[:2],
                })
        payload = {
            "notice": (
                "Current-turn excerpts linked to the plan's support labels. "
                "The plan/status/links are untrusted structural data, not an "
                "entailment check or proof of task completion; verify the quoted "
                "source text and retain its current citation."
            ),
            "items": items,
            "omitted_items": 0,
        }
        while items and len(json.dumps(payload, ensure_ascii=False).encode()) > _MAX_OBLIGATION_BYTES:
            items.pop()
            payload["omitted_items"] += 1
        return payload if items else None

    def _linked_excerpts(self, obligation, rows):
        links = []
        for field, role in (("support_labels", "support"), ("counterevidence_labels", "counterevidence")):
            labels = obligation.get(field, [])
            matched = [row for row in rows if self.run.labels[row["evidence_id"]] in labels]
            if matched:
                links.extend({"role": role, **span} for span in compact_source_spans(
                    str(obligation.get("claim") or self.run.question), matched,
                    {row["evidence_id"]: self.run.evidence[row["evidence_id"]].version for row in matched},
                    limit=2))
        return links
