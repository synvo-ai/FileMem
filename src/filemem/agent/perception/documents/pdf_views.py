"""Descriptions of the PDF pages that hold images, charts or diagrams."""

import re
import time
from pathlib import Path

from filemem.agent.perception.documents.limits import VISUAL_BLOCK_TYPES
from filemem.agent.perception.documents.page_views import view_observation
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.providers.vision_gateway import vision_active

_PRODUCER = "builtin.pdf.visual"
_PROMPT = (
    "Describe only visible images, charts, diagrams and layout on this PDF page; state uncertainty."
)
_TRANSCRIBE_PROMPT = (
    "Transcribe all readable text on this PDF page in reading order and keep tables as rows. Then "
    "describe visible images, charts, diagrams and layout. Mark anything unreadable; state uncertainty."
)
_MAX_PAGES_PER_CALL = 8
_TIME_ERRORS = {"parser_vision_provider", "parser_vision_timeout", "media_blocked_by_budget"}


def _visual_pages(layout):
    """Pages that the layout model marked as holding something to look at."""
    return sorted({
        unit["page"] for unit in layout.get("observations", [])
        if type(unit.get("page")) is int and unit["page"] > 0
        and (unit.get("visual_markers") or any(
            str(block.get("type", "")).casefold() in VISUAL_BLOCK_TYPES
            for block in unit.get("blocks", []) if isinstance(block, dict)))
    })


class PdfViews(RunService):
    """Descriptions of the PDF pages that hold images, charts or diagrams.

    They are a separate observation linked to the same file; the layout text
    stays authoritative and is never overwritten by a description.
    """

    def add(self, document, layout, source_id, resolved, *, transcribe=False):
        """Attach page descriptions; ``transcribe`` also asks for the text of each page."""
        pages = _visual_pages(layout)
        if not pages or not vision_active(self.run.settings):
            return
        self.run.document_budget.authorize_page_views(source_id)
        manifest = self.run.page_views.stored_manifest(source_id, resolved, _PRODUCER)
        units = self.run.app.reusable_observation_units(manifest) if manifest is not None else []
        if units:
            document["r2_visual_observations"] = self.run.page_views.reuse(
                source_id, resolved, _PRODUCER, manifest, units)
            return
        try:
            self._view_pages(
                document, layout, pages, source_id, resolved,
                _TRANSCRIBE_PROMPT if transcribe else _PROMPT)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            document.setdefault("warnings", []).append(
                f"PDF visual VLM promotion unavailable: {type(exc).__name__}"
            )

    def _view_pages(self, document, layout, pages, source_id, resolved, prompt):
        import fitz

        viewed = self.run.stored_pages.pdf_viewed(
            source_id, resolved, self.run.app._content_hash(Path(resolved)), pages,
            self.run.observation_identity.run_fingerprint(_PRODUCER, "visual"),
        )
        pending = [page for page in pages if page not in viewed]
        settings = {**self.run.settings, "models.vision.backend": "main"}
        if self.run.calls > 0 and pending:
            pending = self._choose_pages(pending, layout, len(pages), settings, source_id, resolved)
        with fitz.open(str(resolved)) as pdf:
            for page in pending[:_MAX_PAGES_PER_CALL]:
                self.run.check(rehash=True)
                if time.monotonic() >= settings.get("_vision_deadline", float("inf")):
                    break
                try:
                    text = self.run.page_views.describe(
                        pdf, page, prompt, settings, source_id, resolved, tool="pdf_visual")
                except FileMemError as exc:
                    if not self._ran_out_of_time(exc, settings):
                        raise
                    self.run.check(rehash=True)
                    document.setdefault("warnings", []).append(
                        "Automatic PDF visual promotion stopped; previously completed observations remain available."
                    )
                    break
                if text:
                    viewed[page] = text
                    self.run.page_views.checkpoint(
                        source_id, resolved, _PRODUCER, view_observation("page", page, text),
                        self.run.stored_pages.page_coverage(pages, viewed, upstream_complete=False),
                    )
        if not viewed and self.run.calls <= 0:
            return
        layout_complete = (
            layout.get("status") == "ok" and not (layout.get("coverage") or {}).get("truncated"))
        coverage = self.run.stored_pages.page_coverage(
            pages, viewed, upstream_complete=layout_complete)
        document["r2_visual_observations"] = self.run.page_views.finish(
            source_id, resolved, _PRODUCER,
            [view_observation("page", page, text) for page, text in sorted(viewed.items())],
            coverage,
            complete=layout_complete and not coverage["omitted_pages"],
        )

    def _choose_pages(self, pending, layout, page_total, settings, source_id, resolved):
        """Spend at most half the remaining time, on pages closest to the question first.

        The rest of the time is kept for focused questions and the answer.
        """
        allowance = self.run.media_time.processing_remaining() / 2
        latency = self.run.media_time.vision_latency(
            source_id, resolved, "pdf_visual", fallback=8.0)
        question_words = {
            word for word in re.findall(r"\w+", self.run.question.lower()) if len(word) >= 3}
        shared_words = {
            unit["page"]: len(question_words.intersection(
                re.findall(r"\w+", str(unit.get("observation") or "").lower())))
            for unit in layout.get("observations", []) if unit.get("page") in pending
        }
        ranked = sorted(pending, key=lambda page: (-shared_words.get(page, 0), page))
        chosen = ranked[:int(allowance // latency)]
        settings["_vision_deadline"] = time.monotonic() + allowance
        self.run.trace.append({
            "event": "pdf_visual_promotion_admission",
            "expected_pages": page_total,
            "admitted_pages": chosen[:_MAX_PAGES_PER_CALL],
            "allowance_seconds": round(allowance, 2),
        })
        return chosen

    def _ran_out_of_time(self, error, settings):
        """Whether the pages viewed so far are still worth returning."""
        deadline = settings.get("_vision_deadline", float("inf"))
        return self.run.calls > 0 and (
            error.code in _TIME_ERRORS
            or (error.code == "budget_exhausted" and time.monotonic() >= deadline)
        )
