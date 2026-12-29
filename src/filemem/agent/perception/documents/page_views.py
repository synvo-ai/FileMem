"""Describing rendered document pages with the main vision model."""

from filemem.agent.service import RunService


def view_observation(prefix, page, text):
    return {"locator": f"{prefix}:{page}:visual", "observation": text, "page": page}


class PageViews(RunService):
    """Describing rendered document pages with the main vision model."""

    def describe(self, pdf, page_number, prompt, settings, source_id, resolved, *, tool):
        import fitz

        pixmap = pdf.load_page(page_number - 1).get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        text, _ = self.run.media_time.describe_with_usage(
            settings, pixmap.tobytes("png"), prompt, source_id, resolved,
            lambda *_args, **_kwargs: self.run.authorize_send(),
            lambda: self.run.check(rehash=True), tool=tool,
        )
        return text

    def stored_manifest(self, source_id, resolved, producer):
        return self.run.app.reusable_observation_manifest(
            source_id, resolved, "visual", producer=producer,
            processing_fingerprint=self.run.observation_identity.run_fingerprint(producer, "visual"),
        )

    def reuse(self, source_id, resolved, producer, manifest, units):
        """Register the stored descriptions of a complete earlier pass."""
        return self.run.observation_store.register(
            source_id, resolved,
            {"mode": "visual", "status": "ok",
             "coverage": manifest["coverage"],
             "warnings": manifest["warnings"],
             "observations": [
                 {"locator": unit["locator"], "observation": unit["text"]} for unit in units
             ]},
            producer,
        )

    def checkpoint(self, source_id, resolved, producer, observation, coverage):
        """Store one page at once, so an interruption does not lose paid work."""
        self.run.observation_store.register(
            source_id, resolved,
            {"mode": "visual", "status": "partial", "coverage": coverage,
             "warnings": ["visual_promotion_in_progress"],
             "observations": [observation]},
            producer,
        )

    def finish(self, source_id, resolved, producer, observations, coverage, *, complete):
        return self.run.observation_store.register(
            source_id, resolved,
            {"mode": "visual", "status": "ok" if complete else "partial", "coverage": coverage,
             "warnings": [] if complete else ["visual_budget_partial"],
             "observations": observations},
            producer,
        )
