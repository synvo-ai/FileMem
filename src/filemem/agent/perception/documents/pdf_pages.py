"""Looking at rendered PDF pages, tables and per-page counts."""

import re
import time
from pathlib import Path

from filemem.agent.perception.documents.page_counts import page_ranges
from filemem.agent.perception.policy import MEDIA_INSPECTION_FAILURES
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.ingestion import portable_pdf_name_shell
from filemem.providers.vision_gateway import vision_active


class PdfPageInspection(RunService):
    """Looking at rendered PDF pages, tables and per-page counts."""

    @staticmethod
    def metadata_only_read(result):
        """Whether a PDF read returned only its synthetic metadata shell."""
        evidence = result.get("evidence") if isinstance(result, dict) else None
        return bool(evidence) and all(
            str(getattr(item, "locator", "") or "") == "source-metadata"
            or bool(re.match(r"^\[source file metadata\]", str(getattr(item, "text", "")), re.I))
            or (getattr(item, "path", None) is not None
                and portable_pdf_name_shell(item.path, getattr(item, "text", "")))
            for item in evidence
        )

    @staticmethod
    def question_needs_visual_inspection(question):
        return bool(re.search(
            r"\b(?:annotat(?:ion|ed|ions)|highlight(?:ed|s|ing)?|marked|circled|"
            r"handwritten|charts?|graphs?|diagrams?|figures?|visual|appearance|"
            r"color|colour|signature|stamp|image content|images?|photos?|pictures?)\b",
            str(question or ""), re.I,
        ))

    def inspect_table(self, source_id, path, question, *, page=None):
        """Charge opt-in detail work against the existing shared media allowance."""
        from filemem.files.visual_detail import MAX_SECONDS
        remaining = min(MAX_SECONDS, self.run.media_time.media_remaining(),
                        self.run.settings.get("models.vision.timeout_sec", 300))
        if remaining <= 0:
            raise FileMemError("No shared media time remains for table inspection.", "media_budget_exhausted", 1)
        if self.run.image_inspection_calls >= self.run.images.budget():
            raise FileMemError("Image inspection call budget exhausted.", "vision_inspection_budget", 1)
        self.run.image_inspection_calls += 1
        deadline = time.monotonic() + remaining
        def control():
            self.run.media_time.check()
            self.run.check(rehash=True)
        def work():
            control()
            if page is None:
                return self.run.app._inspect_image_detail(source_id, path, question,
                                                      _check=control, _deadline=deadline)
            return self.run.app._inspect_image(source_id, path, question, page,
                                           _check=control, _deadline=deadline)
        result = self.run.media_time.work(work, media_mode="table_detail")
        self.run.check(rehash=True)
        return result

    def refine_table(self, result, evidence, source_id, path, question):
        """Add located page evidence separately; structure heuristics prove no facts."""
        from filemem.files.visual_detail import enabled, table_structure_needs_detail
        if Path(path).suffix.lower() != ".pdf" or not enabled(self.run.settings, question, modality="pdf"):
            return result
        if not table_structure_needs_detail("\n".join(item.text for item in evidence)):
            result["detail_status"] = "existing_simple_table"
            return result
        pages = sorted({int(match.group(1)) for item in evidence
                        if (match := re.match(r"^page:(\d+)(?:$|:|/)", str(item.locator or "")))})
        if len(pages) != 1 or any(not re.match(r"^page:\d+(?:$|:|/)", str(e.locator or "")) for e in evidence):
            result["detail_status"] = "page_selection_required"
            result["detail_page_choices"] = [{"page": p, "start_line": min(
                item.start_line for item in evidence
                if re.match(rf"^page:{p}(?:$|:|/)", str(item.locator or "")))} for p in pages]
            return result
        if self.run.settings.get("models.vision.backend") != "main" or not vision_active(self.run.settings):
            result["detail_status"] = "main_vision_required"
            return result
        # All retained text is live-valid before the page send and publication.
        for item in evidence:
            self.run.app._validate_evidence(item)
        try:
            observed = self.inspect_table(source_id, path, question, page=pages[0])
        except FileMemError as exc:
            if exc.code not in MEDIA_INSPECTION_FAILURES | {"budget_exhausted", "media_budget_exhausted", "vision_inspection_budget", "parser_timeout", "parser_error"}:
                raise
            self.run.check(rehash=True)
            result["detail_status"] = "unavailable"
            result["detail_error"] = {"code": exc.code, "message": str(exc)}
            return result
        _, resolved, _ = self.run.filesystem.resolve({"source_id": source_id, "path": path})
        visual = self.run.observation_store.register(source_id, resolved,
            {**observed, "mode": "pdf_page_query", "query": question, "page": pages[0]},
            "builtin.vision.inspect")
        result.setdefault("visual_observations", []).append(visual)
        result["evidence"].extend(visual.get("evidence", []))
        result["detail_status"] = "page_visual_added"
        boundary = ("One located page was inspected separately at R4 for table detail; "
                    "text/geometry and visual evidence remain distinct and coverage is not exhaustive.")
        coverage = result.get("coverage")
        result["coverage"] = ({**coverage, "table_detail": boundary} if isinstance(coverage, dict)
                              else str(coverage or "") + " " + boundary)
        return result

    def note_pages_seen(self, source_id, path, version, pages, page_count=None):
        """Application-observed page coverage for one PDF version; not a content claim."""
        entry = self.run.visual_pages_seen.setdefault((source_id, str(path), version),
                                                  {"pages": set(), "page_count": None})
        entry["pages"].update(pages)
        if page_count:
            entry["page_count"] = page_count
        return entry

    def visual_sweep_receipt(self, entry):
        page_count = entry["page_count"]
        inspected = sorted(entry["pages"])
        receipt = {"inspected_pages": page_ranges(inspected),
                   "inspected_count": len(inspected)}
        if page_count:
            missing = [n for n in range(1, page_count + 1) if n not in entry["pages"]]
            receipt.update(page_count=page_count, uninspected_pages=page_ranges(missing),
                           all_pages_inspected=not missing)
        remaining = max(0, self.run.images.budget() - self.run.image_inspection_calls)
        receipt["remaining_image_budget"] = remaining
        receipt["hint"] = (
            "Rendered-page coverage of this PDF version in this answer. When the question asks to "
            "count, list or compare visual elements across the whole document, keep inspecting the "
            "uninspected pages in joint batches until all pages are inspected or the budget ends; "
            "otherwise report the uninspected pages as a coverage limitation."
        )
        return receipt

    @staticmethod
    def page_count(path, coverage=None):
        """Read decoder inventory; optionally fall back to a matching receipt.

        Call only after source/path authorization. The caller must establish
        source version and processing-fingerprint compatibility for coverage.
        Source/model prose never supplies a document boundary.
        """
        try:
            import fitz
            with fitz.open(str(path)) as document:
                count = document.page_count
            if type(count) is int and count > 0:
                return count
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
        count = coverage.get("source_pages") if isinstance(coverage, dict) else None
        return count if type(count) is int and count > 0 else None
