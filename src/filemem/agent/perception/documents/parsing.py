"""The parse_document tool: layout-aware reading of PDF and Office files."""

from pathlib import Path

from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.providers.vision_gateway import layout_model_active

_OFFICE_SUFFIXES = {".docx", ".pptx", ".xlsx"}


class DocumentParsing(RunService):
    """The parse_document tool: layout-aware reading of PDF and Office files."""

    def parse(self, call):
        args = self.run.media_time.parse_facade_file_args(call, "Document")
        source_id, path = args["source_id"], args["path"]
        _, resolved, _ = self.run.filesystem.resolve({"source_id": source_id, "path": path})
        suffix = Path(resolved).suffix.lower()
        if suffix in _OFFICE_SUFFIXES:
            return self.run.office_parsing.parse(source_id, path, resolved)
        if suffix != ".pdf":
            raise FileMemError(
                "parse_document supports only PDF, DOCX, PPTX and XLSX files; use read for other formats.",
                "invalid_tool", 2,
            )
        if not layout_model_active(self.run.settings):
            return self.run.pdf_native.parse(source_id, path, resolved)
        layout = self.run.pdf_layout.read(source_id, path, resolved)
        document = self.run.observation_store.register(
            source_id, resolved, layout, self.run.pdf_layout.PRODUCER)
        self.run.pdf_views.add(document, layout, source_id, resolved)
        return document
