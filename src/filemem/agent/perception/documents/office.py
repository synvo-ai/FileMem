"""Reading Office files: native text first, then rendered pages."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

from filemem.agent.perception.documents.limits import OFFICE_R2_MAX_UNITS
from filemem.agent.perception.documents.native_text import read_native_text
from filemem.agent.perception.documents.page_layout import unit_observation
from filemem.agent.service import RunService
from filemem.ingestion.portable.media import transcript_result
from filemem.providers.vision_gateway import vision_active

_PRODUCER = "builtin.office_r2.mineru"
_MAX_NATIVE_UNITS = 512
_MAX_PROVIDER_SECONDS = 30
# Below these remaining seconds a render or a visual pass is not worth starting.
_MIN_RENDER_SECONDS = 8
_MIN_VIEW_SECONDS = 12


class OfficeParsing(RunService):
    """Reading Office files: native text first, then rendered pages.

    Rendering happens only for an explicit parse_document call. When it is not
    possible, the native text is still returned, with a warning.
    """

    def parse(self, source_id, path, resolved):
        document = read_native_text(self.run, source_id, path)
        self._add_native_units(document, source_id, path)
        has_layout = self._reuse_layout(document, source_id, resolved)
        uses_mineru = self.run.settings.get("models.vision.backend") == "mineru"
        if not has_layout and uses_mineru:
            self.run.document_budget.authorize_page_layout(source_id)
        if self.run.media_time.processing_remaining() <= _MIN_RENDER_SECONDS:
            return document
        if not has_layout and uses_mineru:
            with self._optional(document, "Office R2 promotion"), self._rendered(resolved) as pdf_path:
                self._add_layout(document, pdf_path, source_id, resolved)
                if self.run.media_time.processing_remaining() > _MIN_VIEW_SECONDS:
                    self.run.document_budget.authorize_page_views(source_id)
                    with self._optional(document, "Office visual VLM promotion"):
                        self._add_views(
                            document, pdf_path, source_id, resolved,
                            " Office visual observations are page-checkpointed; "
                            "coverage remains partial until every rendered page is processed.")
        elif vision_active(self.run.settings):
            # Page layout is visual evidence even without image or chart markers.
            self.run.document_budget.authorize_page_views(source_id)
            with (self._optional(document, "Office native visual VLM promotion"),
                  self._rendered(resolved) as pdf_path):
                self._add_views(
                    document, pdf_path, source_id, resolved,
                    " Main VLM visual observations were added with a full-page coverage receipt.")
        return document

    @staticmethod
    @contextmanager
    def _optional(document, step):
        """Turn a failure of one rendering step into a warning on the document."""
        try:
            yield
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            document.setdefault("warnings", []).append(f"{step} unavailable: {type(exc).__name__}")

    @contextmanager
    def _rendered(self, resolved):
        """Provide the file as a temporary PDF."""
        from portable_file_parser.external import office_to_pdf

        with tempfile.TemporaryDirectory(prefix="filemem-office-") as work:
            yield self.run.app.provider_work(
                office_to_pdf, Path(resolved), Path(work) / "rendered.pdf",
                timeout=min(_MAX_PROVIDER_SECONDS, self.run.media_time.processing_remaining()),
            )

    def _add_native_units(self, document, source_id, path):
        units = self.run.app.native_units(source_id, path, limit=_MAX_NATIVE_UNITS)
        document["native_units"] = [
            {
                "unit_id": unit.id,
                "locator_kind": unit.locator_kind,
                "locator": unit.locator,
                "fields": unit.fields,
                "warnings": list(unit.warnings),
                "text": unit.text,
                "citable": False,
            }
            for unit in units
        ]
        document["native_units_truncated"] = len(units) == _MAX_NATIVE_UNITS
        document["coverage"] += (
            " Native structured units are included as non-citable R1 observations; "
            "visual/layout fidelity still requires Office R2 promotion."
        )

    def _fingerprint(self):
        return self.run.observation_identity.run_fingerprint(_PRODUCER, "document")

    def _reuse_layout(self, document, source_id, resolved):
        """Attach a complete layout from an earlier call; say whether there was one."""
        manifest = self.run.app.reusable_observation_manifest(
            source_id, resolved, "document",
            producer=_PRODUCER, processing_fingerprint=self._fingerprint(),
        )
        units = self.run.app.reusable_observation_units(manifest) if manifest is not None else []
        if not units:
            return False
        document["r2_observations"] = self.run.observation_store.register(
            source_id, resolved,
            {"mode": "document", "status": "ok",
             "coverage": manifest["coverage"],
             "warnings": manifest["warnings"],
             "observations": [unit_observation(unit) for unit in units]},
            _PRODUCER,
        )
        return True

    def _add_layout(self, document, pdf_path, source_id, resolved):
        """Read the next missing pages and attach every page known so far."""
        import fitz

        with fitz.open(str(pdf_path)) as pdf:
            page_count = pdf.page_count
        pages = self.run.stored_pages.office_parsed(
            source_id, resolved, self.run.app._content_hash(Path(resolved)), page_count,
            self._fingerprint(),
        )
        expected = list(range(1, page_count + 1))
        pending = self.run.document_budget.fit_office_layout(
            source_id, resolved,
            self.run.stored_pages.next_page_batch(expected, pages, limit=OFFICE_R2_MAX_UNITS))
        batch = {}
        if pending:
            batch = transcript_result(self.run.page_layout.read(
                pdf_path, source_id, resolved, pages=pending,
                max_units=len(pending), max_calls=len(pending), max_seconds=_MAX_PROVIDER_SECONDS,
            ))
        pages.update(
            (unit["page"], unit) for unit in batch.get("observations", [])
            if type(unit.get("page")) is int
        )
        read = sorted(pages)
        omitted = [page for page in expected if page not in pages]
        warnings = list(batch.get("warnings") or [])
        if omitted and "coverage_partial" not in warnings:
            warnings.append("coverage_partial")
        document["r2_observations"] = self.run.observation_store.register(
            source_id, resolved,
            {
                "mode": "document", "status": "partial" if omitted else "ok", "query": None,
                "coverage": {
                    "source_pages": page_count,
                    "processed_units": len(read),
                    "expected_units": page_count,
                    "processed_pages": read,
                    "omitted_pages": omitted,
                    "truncated": bool(batch.get("coverage", {}).get("truncated")),
                },
                "warnings": warnings,
                "observations": [pages[page] for page in read],
            },
            _PRODUCER,
        )
        document["coverage"] += (
            " Office was rendered through LibreOffice and promoted to "
            f"{len(read)}/{page_count} checkpointed R2 MinerU pages."
        )

    def _add_views(self, document, pdf_path, source_id, resolved, coverage_note):
        views = self.run.office_views.describe_pages(pdf_path, source_id, resolved)
        if views:
            document["r2_visual_observations"] = views
            document["coverage"] += coverage_note
