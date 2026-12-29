"""Time estimates and batch limits for document parsing."""

from filemem.agent.perception.documents.limits import OFFICE_R2_MAX_UNITS, OFFICE_VISUAL_MAX_PAGES
from filemem.agent.service import RunService


class DocumentBudget(RunService):
    """Time estimates and batch limits for document parsing."""

    def authorize_page_layout(self, source_id):
        """Check that pages of this source may be sent to the layout model."""
        self._authorize(source_id, {"models.vision.backend": "mineru"})

    def authorize_page_views(self, source_id):
        """Check that pages of this source may be sent to the main vision model."""
        self._authorize(source_id, {"models.vision.backend": "main", "models.answering.vision": True})

    def _authorize(self, source_id, route):
        settings = {**self.run.settings, **route}
        self.run.app._authorize_vision(source_id, settings)
        self.run.app._authorize_disclosure(
            settings,
            [*self.run.lineage.values(), *self.run.filesystem.observations.values(),
             *self.run.observations.values()],
            self.run.used_memory,
        )

    def fit_office_layout(self, source_id, path, pending):
        """Cut a page batch to the remaining time; refuse if not one page fits."""
        return self._fit(source_id, path, pending,
                         self.office_parse_batch_limit, self.office_preflight_budget)

    def fit_office_views(self, source_id, path, pending):
        """Cut a batch of page views to the remaining time; refuse if not one fits."""
        return self._fit(source_id, path, pending,
                         self.office_visual_batch_limit, self.office_visual_preflight_budget)

    @staticmethod
    def _fit(source_id, path, pending, batch_limit, preflight):
        if not pending:
            return []
        limit = batch_limit(source_id, path, len(pending))
        if limit <= 0:
            preflight(source_id, path, page_count=1)
        batch = pending[:max(0, limit)]
        preflight(source_id, path, page_count=len(batch))
        return batch

    def office_preflight_budget(self, source_id, path, *, page_count):
        if page_count <= 0:
            return
        mineru_latency = self.run.action_costs.vision_latency_ms(
            source_id, path, {"portable_document"},
        )
        estimate = page_count * (mineru_latency / 1000 if mineru_latency is not None else 8.0)
        self.run.media_time.preflight(
            source_id, path, expected_seconds=estimate,
            action="Office R2 MinerU page batch",
        )

    def office_parse_batch_limit(self, source_id, path, pending_count):
        """Fit the next bounded Office MinerU page batch to remaining time."""
        if pending_count <= 0:
            return 0
        latency = self.run.media_time.vision_latency(
            source_id, path, "portable_document", fallback=8.0,
        )
        remaining = min(30.0, self.run.media_time.processing_remaining())
        fit = max(0, int(remaining // latency))
        return min(pending_count, OFFICE_R2_MAX_UNITS, fit)

    def office_visual_preflight_budget(self, source_id, path, *, page_count):
        if page_count <= 0:
            return
        calls = page_count
        latency = self.run.action_costs.vision_latency_ms(
            source_id, path, {"office_visual"},
        )
        estimate = calls * (latency / 1000 if latency is not None else 8.0)
        self.run.media_time.preflight(
            source_id, path, expected_seconds=estimate,
            action="bounded Office visual promotion",
        )

    def office_visual_batch_limit(self, source_id, path, pending_count):
        """Fit the next bounded Office visual batch within measured run time."""
        if pending_count <= 0:
            return 0
        latency = self.run.media_time.vision_latency(
            source_id, path, "office_visual", fallback=8.0,
        )
        remaining = self.run.media_time.processing_remaining()
        # Keep a small reserve for write-back and answer synthesis. A larger
        # later call can resume any pages left behind by this batch.
        fit = max(0, int(remaining // latency))
        return min(pending_count, OFFICE_VISUAL_MAX_PAGES, fit)
