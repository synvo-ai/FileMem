"""Projecting fields and reductions over the members of a collected set."""

import copy
from pathlib import Path

from filemem.agent.answers.wording.coverage import classify_coverage
from filemem.agent.service import RunService
from filemem.knowledge.policy.contracts import Evidence

_NATIVE_VALUE_FIELDS = {"spreadsheet_values", "spreadsheet_rows", "audio_regions", "video_tracks"}
# Storage details that a cited row must not show to the model.
_INTERNAL_KEYS = (
    "chunk_id", "document_id", "document_version", "absolute_path", "start_line", "end_line",
)


class SetProjection(RunService):
    """Projecting fields and reductions over the members of a collected set."""

    def project(self, request, collected):
        from filemem.files.set_boundary import boundary_ledger_summary
        from filemem.claims.set_claims import capture_set_support

        args = request.args
        projected = self.run.app.map_extract(
            collected["set_id"], request.fields, limit=request.page_limit,
            reduce=request.group_operation if request.groups else args.get("reduce"),
            labels=request.labels,
            offset=args.get("offset", 0),
            where=args.get("where"), reduce_label=args.get("reduce_label"),
            group_by=args.get("group_by"),
        )
        strict_support = capture_set_support(self.run, collected, projected)
        # Retain the full bounded per-file ledger privately, expose its summary.
        self.run.coverage_receipts[-1]["boundary_entries"] = (
            projected.get("coverage_receipt") or {}).pop("_boundary_entries", [])
        self._cite_located_values(request.fields, collected, projected)
        projected.pop("row_members", None)
        if isinstance(strict_support, dict) and strict_support.get("boundary_ledger"):
            projected["boundary_ledger"] = boundary_ledger_summary(strict_support["boundary_ledger"])
        for key in ("continuation_applied", "boundary_notice", "extension_variant_hint"):
            if collected.get(key):
                projected[key] = collected[key]
        projected["offset"] = collected.get("offset", 0)
        projected["next_offset"] = collected.get("next_offset")
        projected["limit"] = request.page_limit
        projected["text_coverage"] = copy.deepcopy(collected.get("text_coverage"))
        self._complete_receipt(request, projected, strict_support)
        reduction = projected.get("reduction")
        if projected.get("complete") and (not reduction or reduction.get("complete", False)):
            self.run.set_pages.complete_chain(
                collected.get("set_id"), request.fields, request.labels, args.get("where"))
        boundary = (projected.get("certificate") or {}).get("set_boundary")
        projected["coverage_status"] = classify_coverage(projected, boundary=boundary or collected)
        if projected.get("complete"):
            projected["content_citation_required"] = True
        elif collected.get("next_offset") is None:
            projected["continuation"] = {"status": "terminal_partial", "next_offset": None}
        projected["next_action"] = self._next_action(request, collected, projected)
        return projected

    def _complete_receipt(self, request, projected, strict_support):
        """Add the projection's completeness to the receipt of this page.

        The member paths let later checks tell a complete metadata projection
        from complete content inspection.
        """
        receipt, reduction = self.run.coverage_receipts[-1], projected.get("reduction")
        reduced = reduction.get("complete", True) if isinstance(reduction, dict) else True
        receipt.update(
            complete=bool(projected.get("complete") and reduced),
            content_complete=bool(projected.get("content_complete")),
            reduction=reduction,
            strict_set_support=strict_support,
            coverage_receipt=copy.deepcopy(projected.get("coverage_receipt")),
            path_prefix=request.args.get("path_prefix"),
            member_paths=sorted({
                row["path"] for row in projected.get("rows", [])
                if isinstance(row, dict) and isinstance(row.get("path"), str)
            }),
        )
        if request.groups:
            receipt.update(
                group_by=copy.deepcopy(request.args["group_by"]),
                group_reduce=request.group_operation or "count",
                reduce_label=request.args.get("reduce_label"),
            )

    def _cite_located_values(self, fields, collected, projected):
        """Give each member's first located date or label value a citation label."""
        value_fields = [field for field in ("label_values", "date_values") if field in fields]
        if not value_fields or "path" not in fields:
            return
        members = projected.get("row_members") or collected.get("members", [])
        for row, member in zip(projected.get("rows", []), members):
            if not isinstance(row, dict):
                continue
            for value in (item for field in value_fields for item in row.get(field) or []):
                evidence = self._evidence_for(value, member) if isinstance(value, dict) else None
                if evidence is None:
                    continue
                self.run.ledger.record([evidence])
                self.run.ledger.select([evidence])
                value["citation"] = f"[{self.run.labels[evidence.id]}]"
                for key in _INTERNAL_KEYS:
                    value.pop(key, None)
                break

    def _evidence_for(self, value, member):
        """Return the indexed chunk behind a projected value if both still agree."""
        chunk_id, source_id = value.get("chunk_id"), member.get("source_id")
        if not isinstance(chunk_id, str):
            return None
        row = self.run.app.store.db.execute(
            "SELECT c.id, c.text, c.locator, c.start_line, c.end_line, "
            "d.id AS document_id, d.version, d.path "
            "FROM chunks c JOIN documents d ON d.id=c.document_id "
            "WHERE c.id=? AND d.source_id=?",
            (chunk_id, source_id),
        ).fetchone()
        if row is None:
            return None
        root = self.run.app._source(source_id)["root"]
        excerpt = value.get("evidence_text")
        agrees = (
            row["path"] == str(Path(root) / member.get("path"))
            and row["document_id"] == value.get("document_id")
            and row["version"] == value.get("document_version")
            and value.get("locator") == (
                row["locator"] or f"line:{row['start_line']}-{row['end_line']}")
            and isinstance(excerpt, str) and excerpt and excerpt in row["text"]
        )
        if not agrees:
            return None
        return Evidence(
            id=row["id"],
            source_id=source_id,
            document_id=row["document_id"],
            version=row["version"],
            path=row["path"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            text=row["text"],
            locator=row["locator"],
            certifies=("TEXT-VERBATIM",),
        )

    @staticmethod
    def _next_action(request, collected, projected):
        """Say what the rows can support and what to do next; the most specific wins."""
        fields = request.fields
        if projected.get("grouping") is not None:
            return (
                "Grouped values are computations over selected records, not semantic scope certificates. "
                "Inspect grouping.complete, unresolved members and coverage_receipt. "
                "Partial pages are not merged into a global group total. "
                "For a strict group claim, use the existing typed reduction path on an explicitly "
                "filtered group with complete coverage and source operands; do not submit this "
                "grouped result as an ungrouped aggregate receipt."
            )
        if "presentation_fields" in fields:
            return (
                "Presentation fields are deterministic R1 summaries for slide count, "
                "font declarations, bold flags and transition XML; they are not content "
                "citations. Read selected PPTX source units and cite their returned "
                "evidence for these fields. Use parse_document for visual claims about "
                "images, charts or rendered layout that the native fields do not capture."
            )
        if "native_fields" in fields and _NATIVE_VALUE_FIELDS & set(fields):
            return (
                "Native projection is structured evidence, not full semantic content. "
                "Read or promote the selected sources before making a content claim."
            )
        if projected.get("complete"):
            return (
                "Projection complete. Rows are deterministic metadata, not content citations; "
                "for factual/profile claims, read the selected source files or indexed units "
                "and cite those content evidence labels before answering."
            )
        if collected.get("next_offset") is None:
            return (
                "This projection is terminally partial for the current boundary; there is no next page. "
                "Inspect text_coverage and unresolved fields. Repeating this set or adding count "
                "cannot make it complete. Recover a relevant missing representation, explicitly "
                "replace the boundary with a task-justified scope, or report the unresolved coverage. "
                "Do not infer absence, exact totals or a complete profile from this partial result."
            )
        return (
            "Projection is not complete. Continue the same persisted set with "
            f"set_id={collected['set_id']}, offset={collected.get('next_offset')}, "
            f"limit={request.page_limit}, and the same fields/labels before an all/count claim."
        )
