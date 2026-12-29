"""Descriptions of rendered Office pages and slides."""

from pathlib import Path

from filemem.agent.perception.documents.limits import OFFICE_VISUAL_MAX_PAGES
from filemem.agent.perception.documents.page_views import view_observation
from filemem.agent.service import RunService

_PRODUCER = "builtin.office.visual"
_PROMPT = (
    "Describe visible typography, title emphasis, layout, images, charts and diagrams on this "
    "Office page or slide. State uncertainty and do not infer effects that are not visible in the "
    "rendered page."
)


class OfficeViews(RunService):
    """Descriptions of rendered Office pages and slides."""

    def describe_pages(self, pdf_path, source_id, resolved):
        """Describe the next missing pages; return all known ones, or None.

        The rendered file defines how many pages there are, so an older receipt
        for fewer pages never counts as complete.
        """
        import fitz

        with fitz.open(str(pdf_path)) as pdf:
            if pdf.page_count <= 0:
                raise ValueError("Office render has no valid page inventory")
            pages = list(range(1, pdf.page_count + 1))
            manifest = self.run.page_views.stored_manifest(source_id, resolved, _PRODUCER)
            units = self._complete_units(manifest, pages)
            if units:
                return self.run.page_views.reuse(source_id, resolved, _PRODUCER, manifest, units)
            viewed = self.run.stored_pages.office_viewed(
                source_id, resolved, self.run.app._content_hash(Path(resolved)), pages,
                self.run.observation_identity.run_fingerprint(_PRODUCER, "visual"),
            )
            pending = self.run.document_budget.fit_office_views(
                source_id, resolved,
                self.run.stored_pages.next_page_batch(pages, viewed, limit=OFFICE_VISUAL_MAX_PAGES))
            settings = {**self.run.settings, "models.vision.backend": "main",
                        "models.answering.vision": True}
            for page in pending:
                self.run.check(rehash=True)
                text = self.run.page_views.describe(
                    pdf, page, _PROMPT, settings, source_id, resolved, tool="office_visual")
                if text:
                    viewed[page] = text
                    self.run.page_views.checkpoint(
                        source_id, resolved, _PRODUCER, view_observation("office", page, text),
                        self.run.stored_pages.page_coverage(pages, viewed))
        if not viewed:
            return None
        coverage = self.run.stored_pages.page_coverage(pages, viewed)
        return self.run.page_views.finish(
            source_id, resolved, _PRODUCER,
            [view_observation("office", page, text) for page, text in sorted(viewed.items())],
            coverage, complete=not coverage["omitted_pages"])

    def _complete_units(self, manifest, pages):
        """Return the stored descriptions if they cover exactly these pages."""
        coverage = manifest.get("coverage", {}) if manifest is not None else {}
        if coverage.get("expected_units") != len(pages) or coverage.get("processed_pages") != pages:
            return []
        units = self.run.app.reusable_observation_units(manifest)
        expected = {f"office:{page}:visual" for page in pages}
        return units if {unit["locator"] for unit in units} == expected else []
