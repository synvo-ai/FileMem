"""A validated tool request, as handed to the handler that serves it."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filemem.harness.contracts import ToolCall

# How a ``read`` of the compact tool surface is served. ``TEXT`` reads are
# translated to the plain document reader; the others have their own handler.
TEXT, FOCUSED_TEXT, IMAGE, PDF_PAGES, PDF_TABLE = (
    "text", "focused_text", "image", "pdf_pages", "pdf_table",
)


@dataclass
class ReadRequest:
    """The document selection of one ``read`` call."""

    args: dict
    route: str = TEXT
    # The limit the model asked for, when the application lowered it.
    limit_before_bounding: Any = None
    # A question selects ranked excerpts, so a line locator beside it is dropped.
    start_line_ignored: bool = False
    # The question needs the page image, but no page has been located yet.
    needs_page_locus: bool = False

    @property
    def batch(self):
        return "paths" in self.args

    @property
    def suffix(self):
        return Path(str(self.args.get("path", ""))).suffix.lower()

    @property
    def looks_at_pixels(self):
        return self.route in {IMAGE, PDF_PAGES, PDF_TABLE}


@dataclass
class ToolRequest:
    """One tool call after its arguments were repaired, checked and routed."""

    call: ToolCall
    facade: bool
    args: Any = None
    read: ReadRequest | None = None
    # Changes the application made to the arguments, reported to the model.
    argument_notice: str | None = None
    # Advice from the application that does not block the call.
    controller_notices: list[str] = field(default_factory=list)
    # Earlier evidence this call replaced; reported once, even if delivery fails.
    freshness_notice: dict | None = None
    # The result is navigation returned instead of running the call.
    deliver_directly: bool = False
