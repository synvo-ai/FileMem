"""Reading a PDF without a layout model: its own text, then a look at some pages."""

from filemem.agent.perception.documents.native_text import read_native_text
from filemem.agent.perception.documents.page_counts import page_ranges
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.providers.vision_gateway import vision_active

# A page with fewer characters than this is treated as a scan.
_MIN_TEXT_CHARACTERS = 20
# Smaller images are usually logos or icons.
_MIN_IMAGE_SHARE = 0.05


def _visual_marker(page, text):
    """Say why a page must be seen, or return None when its text is enough."""
    if len(text.strip()) < _MIN_TEXT_CHARACTERS:
        return "scan"
    page_area = abs(page.rect.width * page.rect.height) or 1
    for image in page.get_image_info():
        left, top, right, bottom = image["bbox"]
        if (right - left) * (bottom - top) >= _MIN_IMAGE_SHARE * page_area:
            return "image"
    return None


def pages_to_see(resolved):
    """List the pages that are scans or hold a sizeable image."""
    import fitz

    pages = []
    with fitz.open(str(resolved)) as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text()
            marker = _visual_marker(page, text)
            if marker:
                pages.append({"page": number, "visual_markers": [marker], "observation": text})
    return pages


class PdfNative(RunService):
    """Reading a PDF without a layout model.

    The text stored in the file is always returned. Scans and pages with images
    are described by the main vision model when there is one; otherwise a
    warning names them.
    """

    def parse(self, source_id, path, resolved):
        document = read_native_text(self.run, source_id, path)
        document["coverage"] = (
            str(document.get("coverage") or "")
            + " Text stored in the PDF was used; no layout model is configured."
        )
        try:
            pages = self.run.app.provider_work(pages_to_see, resolved)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            document.setdefault("warnings", []).append(
                f"PDF pages could not be rendered: {type(exc).__name__}")
            return document
        if not pages:
            return document
        if vision_active(self.run.settings) and self.run.settings.get("models.answering.vision"):
            try:
                self.run.pdf_views.add(
                    document, {"status": "ok", "observations": pages}, source_id, resolved,
                    transcribe=True)
            except FileMemError as exc:
                if exc.code != "parser_vision_approval_required":
                    raise
                # The stored text is still useful without the images.
                document.setdefault("warnings", []).append(str(exc))
        if not (document.get("r2_visual_observations") or {}).get("observations"):
            numbers = page_ranges(item["page"] for item in pages)
            document.setdefault("warnings", []).append(
                f"PDF pages {numbers} are scans or hold images and were not looked at; "
                "their content is unknown.")
        return document
