"""Reading the layout of PDF pages with the MinerU model."""

from dataclasses import replace

from filemem.agent.service import RunService
from filemem.ingestion.portable.media import FileMemDocumentProviders, run_pdf_parse


def unit_observation(unit):
    """Turn a stored layout unit back into the observation it came from."""
    observation = {"locator": unit["locator"], "observation": unit["text"]}
    if type(unit.get("page")) is int:
        observation["page"] = unit["page"]
    observation["visual_markers"] = unit.get("visual_markers", [])
    return observation


class PageLayout(RunService):
    """Reading the layout of PDF pages with the MinerU model."""

    def read(self, pdf_path, source_id, resolved, *, pages, max_units, max_calls, max_seconds):
        """Parse the given pages, or the whole file when ``pages`` is None.

        ``resolved`` is the original file that permissions and usage refer to.
        """
        from portable_file_parser.tools import ToolLimits, ToolOptions

        provider = FileMemDocumentProviders(
            self.run.app.vision_gateway, self.run.settings,
            lambda *_args, **_kwargs: self.run.authorize_send(),
            lambda: self.run.check(rehash=True), {},
            usage_recorder=self.run.media_time.usage_recorder(
                "vision", source_id, resolved,
                {**self.run.settings, "models.vision.backend": "mineru"},
            ),
        )
        seconds = max(.001, min(max_seconds, self.run.media_time.processing_remaining()))
        options = ToolOptions(pages=pages, limits=replace(
            ToolLimits(), max_units=max_units, max_calls=max_calls, timeout_seconds=seconds))
        return self.run.app.provider_work(
            run_pdf_parse, pdf_path, options=options, providers=provider)
