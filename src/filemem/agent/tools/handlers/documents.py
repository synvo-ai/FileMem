"""Tools that read extracted text from documents."""

import json
from pathlib import Path

from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.harness.contracts import ToolCall
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES
from filemem.knowledge.policy.contracts import Evidence

_STRUCTURED_SUFFIXES = {".pptx", ".xlsx", ".docx", ".ics", ".eml"}


class DocumentHandlers(RunService):
    """Tools that read extracted text from documents."""

    def read_document(self, request):
        args = request.args
        self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args.get("path", ".")}
        )
        result = self.run.app.read_document(**args)
        if request.read is not None and request.read.limit_before_bounding is not None:
            result["requested_limit"] = request.read.limit_before_bounding
            result["limit"] = args.get("limit", 1)
        self._admit(result["evidence"])
        result["evidence"] = self._wire(result["evidence"])
        return result

    def read_documents(self, request):
        """Read one bounded range, or the best matches, from each listed file."""
        args = request.args
        question = str(args.get("question") or "").strip()
        if question and any(
            Path(path).suffix.casefold() in (IMAGE_SUFFIXES | AUDIO_SUFFIXES | VIDEO_SUFFIXES)
            for path in args["paths"]
        ):
            raise FileMemError(
                "Query batches accept extracted-text documents only; use dedicated media tools.",
                "invalid_tool", 2,
            )
        from_compact_batch = request.read is not None and request.read.batch
        line_ignored = "start_line" in args or (
            request.read is not None and request.read.start_line_ignored)
        documents = []
        for path in args["paths"]:
            _source, candidate, _info = self.run.filesystem.resolve(
                {"source_id": args["source_id"], "path": path}
            )
            document = self.run.app.read_document(
                args["source_id"],
                path,
                1 if question else args.get("start_line", 1),
                args.get("limit", 1),
            )
            if question:
                self._rank_within_document(document, question, args, str(candidate))
                if line_ignored:
                    document.setdefault("notices", []).append(
                        "start_line ignored because question selects ranked excerpts."
                    )
            if not from_compact_batch and Path(path).suffix.lower() in _STRUCTURED_SUFFIXES:
                # A short first text page can hide fields such as slide counts,
                # transitions or sheet coordinates. Native rows keep them visible.
                document["native_units"] = self._native_rows(args["source_id"], path, 100)
            documents.append(document)
        self._admit([item for document in documents for item in document["evidence"]])
        for document in documents:
            document["evidence"] = self._wire(document["evidence"])
        result = {
            "documents": documents,
            "requested": len(args["paths"]),
            "completed": len(documents),
            "coverage": "One bounded extracted-text range was requested from every listed path; inspect each document_status and truncated flag.",
        }
        if question:
            result["question"] = question
            result["coverage"] = (
                "Partial per-file query-ranked excerpts, with bounded opening-text fallback "
                "when no content matches. Inspect each document_status, matched_chunks and "
                "truncated flag; this does not establish exhaustive coverage."
            )
        return result

    def parse_document(self, request):
        return self.run.document_parsing.parse(request.call)

    def read_native_units(self, request):
        args = request.args
        path = args.get("path", ".")
        self.run.filesystem.resolve({"source_id": args["source_id"], "path": path})
        return {
            "source_id": args["source_id"],
            "path": path,
            "units": self._native_rows(args["source_id"], path, args.get("limit", 100)),
            "coverage": "Live-valid native extraction units for this indexed file. Structured rows preserve native coordinates and provenance but are not numbered citations; use read_document or search for citable evidence.",
        }

    def search_catalog(self, request):
        args = request.args
        result = self.run.app.search_catalog(
            args["query"], args.get("source_id"), args.get("limit", 20),
            args.get("offset", 0),
        )
        # Catalog hits are legitimate locate evidence, but never content
        # evidence. Register only hits with a live indexed document/version so
        # citations retain normal lineage.
        for item in result.get("items", []):
            if not item.get("document_id") or not item.get("document_version"):
                continue
            path = Path(self.run.app._source(item["source_id"])["root"]) / item["path"]
            evidence = Evidence(
                id=str(item["catalog_id"]),
                source_id=item["source_id"],
                document_id=item["document_id"],
                version=self.run.app._signature_version(path),
                path=str(path),
                start_line=1,
                end_line=1,
                text=f"Located filename: {item['path']}",
                locator=f"catalog:{item['catalog_id']}",
                certifies=("EXIST", "LOCATE", "META"),
            )
            self._admit([evidence])
            item["evidence_id"] = evidence.id
        return result

    def read_focused_text(self, request):
        """Return the chunks of one file that best match the read's question."""
        args = request.args
        source, candidate, _ = self.run.filesystem.resolve({
            "source_id": args["source_id"], "path": args["path"],
        })
        question = args["question"].strip()
        limit = min(10, args.get("limit", 5))
        trace = self.run.app._retrieve(
            question, limit, self.run.knowledge, source["id"], str(candidate))
        self.run.ledger.record(trace.lineage)
        bundle = self.run.knowledge.assemble_context(question, list(trace.hits), [], [])
        only_pdf_metadata = (
            candidate.suffix.casefold() == ".pdf"
            and self.run.pdf_pages.metadata_only_read({"evidence": bundle.evidence})
        )
        if bundle.evidence and not only_pdf_metadata:
            result, evidence = self._ranked_excerpts(request, source["id"], question, trace, bundle)
        else:
            result, evidence = self._opening_text(request, source["id"], candidate, question, limit)
        result["evidence"] = self._wire(evidence)
        if args.get("representation") != "text" and not request.read.needs_page_locus:
            result = self.run.pdf_pages.refine_table(
                result, evidence, source["id"], args["path"], question)
        return result

    def _ranked_excerpts(self, request, source_id, question, trace, bundle):
        path = request.args["path"]
        evidence = list(bundle.evidence)
        try:
            extra = self.run.claim_prompts.focused_read_context(source_id, path, evidence)
        except FileMemError:
            extra = {"following": [], "definitions": []}
        added = extra["following"] + extra["definitions"]
        # Added chunks influence the answer like the ranked hits do: record
        # their lineage and stat pin before use.
        self.run.ledger.record(added)
        evidence += added
        self.run.ledger.select(evidence)
        result = {
            "source_id": source_id,
            "path": path,
            "question": question,
            "evidence": evidence,
            **self._section_context(extra),
            "matched_chunks": len(trace.hits),
            "omitted": bundle.omitted_evidence,
            "coverage": (
                "Question-conditioned lexical excerpts from this one indexed file; "
                "this is not exhaustive file coverage. Use start_line for sequential "
                "continuation or another focused read for a different question."
            ),
        }
        if request.read.start_line_ignored:
            result["notices"] = [
                "This nonvisual text read used question-conditioned retrieval; "
                "the supplied start_line was ignored. To continue sequentially, "
                "omit question. To retrieve more matching chunks, raise limit."
            ]
        return result, evidence

    @staticmethod
    def _section_context(extra):
        if not extra["following"] and not extra["definitions"]:
            return {}
        return {"section_context": {
            "following_chunks": len(extra["following"]),
            "definitions": len(extra["definitions"]),
            "note": ("Added the chunk that follows the top matches and in-document "
                     "definitions of quoted or capitalised terms they use. Matched "
                     "excerpts still do not establish file-wide coverage."),
        }}

    def _opening_text(self, request, source_id, candidate, question, limit):
        """Fall back to the start of the file when no chunk matches the question."""
        path = request.args["path"]
        result, evidence, shell_passed, promoted = self._read_past_metadata(
            request, source_id, path, limit)
        result["question"] = question
        result["matched_chunks"] = 0
        if not promoted:
            if candidate.suffix.casefold() == ".pdf" and self.run.pdf_pages.metadata_only_read(result):
                result["coverage"] += (
                    " No PDF body text was acquired. Use document promotion or a known"
                    " visual page if the task needs content."
                )
            result["coverage"] += (
                " No indexed excerpt matched this question in the selected file; "
                + (
                    "the returned text continues after the metadata shell and does not establish absence."
                    if shell_passed else
                    "the returned range is a sequential fallback and does not establish absence."
                )
            )
        self._admit(evidence)
        return result, evidence

    def _read_past_metadata(self, request, source_id, path, limit):
        """Read the opening range, getting behind an index entry that holds only metadata.

        Returns the result, its evidence, whether a metadata shell was passed,
        and whether the file was promoted through document parsing.
        """
        result = self.run.app.read_document(source_id, path, 1, limit)
        if not self.run.pdf_pages.metadata_only_read(result):
            return result, result["evidence"], False, False
        suffix = Path(str(path)).suffix.casefold()
        if suffix == ".eml":
            # Mail is parsed locally and deterministically, so one file can be
            # raised from a metadata-only index without a model-assisted grant.
            self.run.app.escalate_document(source_id, path)
            indexed = self.run.app.read_document(source_id, path, 1, limit)
            if self._content_items(indexed):
                return indexed, indexed["evidence"], True, False
        elif suffix == ".pdf" and request.args.get("representation") != "text":
            next_line = max(int(item.end_line) for item in result["evidence"]) + 1
            following = self.run.app.read_document(source_id, path, next_line, limit)
            content = self._content_items(following)
            if content:
                return following, content, True, False
            if not request.read.needs_page_locus:
                promoted, content = self._promote_pdf(request.call, source_id, path)
                if content:
                    return promoted, content, False, True
        return result, result["evidence"], False, False

    def _promote_pdf(self, call, source_id, path):
        self.run.escalation_attempted = True
        promoted = self.run.document_parsing.parse(ToolCall(
            call.id,
            "parse_document",
            json.dumps({"source_id": source_id, "path": path}, ensure_ascii=False),
        ))
        ids = {
            str(item.get("evidence_id") or item.get("id"))
            for part in (promoted, promoted.get("r2_visual_observations") or {})
            for item in part.get("evidence", [])
            if isinstance(item, dict)
        }
        content = self._content_items({"evidence": [
            self.run.evidence[item_id] for item_id in ids if item_id in self.run.evidence]})
        if content:
            promoted["coverage"] = (
                str(promoted.get("coverage") or "")
                + " The indexed read contained only a metadata shell, so this explicit, "
                "question-conditioned read promoted the PDF through parse_document."
            )
        return promoted, content

    def _rank_within_document(self, document, question, args, resolved_path):
        """Replace a document's opening range with its best matches, if any."""
        # Preserve actual status/warnings and the full influential opening-read
        # lineage. Ranking is scoped independently to this exact live path.
        self.run.ledger.record(document["evidence"])
        trace = self.run.app._retrieve(
            question, args.get("limit", 1), self.run.knowledge,
            args["source_id"], resolved_path,
        )
        self.run.ledger.record(trace.lineage)
        bundle = self.run.knowledge.assemble_context(question, list(trace.hits), [], [])
        content = self._content_items({"evidence": bundle.evidence})
        document["question"] = question
        document["matched_chunks"] = len(content)
        document["omitted"] = bundle.omitted_evidence
        if content:
            document["evidence"] = content
            document["truncated"] = True
            document["next_start_line"] = None
            document["continuation"] = "ranked_excerpts"
            document["coverage"] = (
                "Partial query-ranked excerpts from this file's current indexed text; "
                "not an exhaustive scan. Use a focused single-file read for more matches "
                "or omit question for sequential continuation."
            )
        else:
            document["coverage"] = (
                "No matching indexed content excerpts; returning the bounded opening "
                "range and actual document status. This does not establish absence "
                "of relevant content. No indexing or perception was triggered."
            )

    def _content_items(self, result):
        return [
            item for item in result.get("evidence", [])
            if not self.run.pdf_pages.metadata_only_read({"evidence": [item]})
        ]

    def _native_rows(self, source_id, path, limit):
        """Structured rows with native coordinates; provenance, not citations."""
        return [
            {
                "unit_id": unit.id,
                "version": unit.version,
                "locator_kind": unit.locator_kind,
                "locator": unit.locator,
                "fields": unit.fields,
                "extractor": unit.extractor,
                "extractor_version": unit.extractor_version,
                "warnings": list(unit.warnings),
                "text": unit.text,
                "citable": False,
            }
            for unit in self.run.app.native_units(source_id, path, limit)
        ]

    def _admit(self, evidence):
        self.run.ledger.record(evidence)
        self.run.ledger.select(evidence)

    def _wire(self, evidence):
        return [self.run.ledger.wire_evidence(item) for item in evidence]
