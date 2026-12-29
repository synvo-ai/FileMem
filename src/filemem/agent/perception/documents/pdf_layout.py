"""The layout text of a PDF, read in page batches that later calls continue."""

from pathlib import Path

from filemem.agent.perception.documents.page_layout import unit_observation
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.ingestion.portable.media import transcript_result

_MAX_PAGES_PER_CALL = 128
_MAX_FOCUS_PAGES = 8


class PdfLayout(RunService):
    """The layout text of a PDF, read in page batches that later calls continue."""

    PRODUCER = "builtin.mineru.portable"

    def read(self, source_id, path, resolved):
        """Return the layout of every page known so far, after reading missing ones."""
        fingerprint = self.run.observation_identity.run_fingerprint(self.PRODUCER, "document")
        manifest = self.run.app.reusable_observation_manifest(
            source_id, resolved, "document",
            producer=self.PRODUCER, processing_fingerprint=fingerprint,
        )
        if manifest is not None and manifest.get("coverage", {}).get("unit_index_version") == 1:
            units = self.run.app.reusable_observation_units(manifest)
            if units:
                return {
                    "mode": "document", "status": "ok", "query": None,
                    "coverage": manifest["coverage"],
                    "warnings": manifest["warnings"],
                    "observations": [unit_observation(unit) for unit in units],
                }
        self.run.document_budget.authorize_page_layout(source_id)
        version = self.run.app._content_hash(Path(resolved))
        known = self.run.stored_pages.pdf_parsed(source_id, resolved, version, fingerprint)
        if isinstance(manifest, dict) and "coverage" in manifest:
            coverage = manifest["coverage"]
        else:
            coverage = self.run.stored_pages.pdf_parsed_coverage(
                source_id, resolved, version, fingerprint)
        warnings = list(manifest.get("warnings", [])) if isinstance(manifest, dict) else []
        page_count = self.run.pdf_pages.page_count(resolved, coverage)
        pending = self._pending_pages((source_id, path), page_count, known)
        truncated = bool(coverage.get("producer_truncated"))
        if pending == []:
            return self._result(known, page_count, coverage, warnings, truncated)
        parsed = self._read_batch(source_id, resolved, pending)
        batch = transcript_result(parsed)
        coverage = parsed.coverage
        counted = coverage.get("source_pages")
        if type(counted) is int and counted > 0:
            page_count = counted
        pages = dict(known)
        pages.update(
            (unit["page"], unit) for unit in batch.get("observations", [])
            if type(unit.get("page")) is int and unit["page"] > 0
        )
        return self._result(
            pages, page_count, coverage, warnings + batch.get("warnings", []),
            truncated or self._lost_content(coverage),
            failed_units=int(coverage.get("failed_units") or 0),
        )

    def _pending_pages(self, file_key, page_count, known):
        """Return the next pages to read, or None when the page count is unknown."""
        if type(page_count) is not int or page_count <= 0:
            return None
        focus = self.run.document_page_focus.get(file_key)
        if focus:
            # Only the pages behind a disputed citation are needed.
            return self.run.stored_pages.next_page_batch(
                [page for page in focus if page <= page_count], known, limit=_MAX_FOCUS_PAGES)
        return self.run.stored_pages.next_page_batch(
            list(range(1, page_count + 1)), known, limit=_MAX_PAGES_PER_CALL)

    def _read_batch(self, source_id, resolved, pending):
        """Read as many pending pages as the remaining time allows."""
        from portable_file_parser.tools import ToolLimits

        action, max_seconds = "PDF MinerU page batch", ToolLimits().timeout_seconds
        media_time = self.run.media_time
        latency = media_time.vision_latency(source_id, resolved, "portable_document", fallback=8.0)
        remaining = min(max_seconds, media_time.processing_remaining())
        calls = min(_MAX_PAGES_PER_CALL, max(0, int(remaining // latency)))
        pages = None
        if pending is not None:
            pages = pending[:calls]
            calls = len(pages)
        if calls <= 0:
            media_time.preflight(
                source_id, resolved,
                expected_seconds=max(latency, remaining + 0.001), action=action)
            raise FileMemError(
                "Cannot start a PDF MinerU page batch within the remaining run budget.",
                "media_blocked_by_budget", 2,
            )
        media_time.preflight(source_id, resolved, expected_seconds=calls * latency, action=action)
        return self.run.page_layout.read(
            Path(resolved), source_id, resolved, pages=pages,
            max_units=_MAX_PAGES_PER_CALL, max_calls=calls, max_seconds=max_seconds,
        )

    @staticmethod
    def _lost_content(coverage):
        """Whether the parser cut content although it read every requested page."""
        requested, processed = coverage.get("requested_units"), coverage.get("processed_units")
        return (
            bool(coverage.get("truncated")) and not coverage.get("failed_units")
            and type(requested) is int and type(processed) is int and processed >= requested
        )

    @staticmethod
    def _result(pages, page_count, coverage, warnings, producer_truncated, failed_units=0):
        read = sorted(pages)
        expected = page_count if type(page_count) is int else None
        complete = (
            bool(expected) and read == list(range(1, expected + 1))
            and not failed_units and not producer_truncated
        )
        if not complete:
            warnings = [*warnings, "coverage_partial"]
        return {
            "mode": "document", "status": "ok" if complete else "partial", "query": None,
            "coverage": {
                **coverage,
                "source_pages": expected,
                "expected_units": expected or len(read),
                "processed_units": len(read),
                "processed_pages": read,
                "omitted_pages": [
                    page for page in range(1, (expected or 0) + 1) if page not in pages],
                "truncated": not complete,
                "failed_units": failed_units,
                "producer_truncated": producer_truncated,
            },
            "warnings": list(dict.fromkeys(warnings)),
            "observations": [pages[page] for page in read],
        }
