"""Bounds and render profile for PDF and Office pages."""

import math

MAX_JOINT_PDF_PAGES = 8
OFFICE_R2_MAX_UNITS = 24
OFFICE_VISUAL_MAX_PAGES = 128
# MinerU block types that mark a page as visual-bearing. Caption blocks count:
# MinerU may emit only the caption for a chart whose image block it skipped.
VISUAL_BLOCK_TYPES = frozenset({
    "image", "picture", "figure", "chart", "diagram",
    "image_caption", "figure_caption", "chart_caption",
})
# Focused PDF page rasterization for the main vision route. Small figure text,
# counts and colours need more than 108 DPI. Joint requests keep a 16 MP total
# so wide multi-page scans do not grow.
PDF_RENDER_MAX_SCALE = 3.0
PDF_RENDER_MAX_EDGE = 3072
PDF_RENDER_MAX_PIXELS = 4_000_000
PDF_RENDER_TOTAL_PIXELS = 16_000_000


def pdf_render_profile(width, height, page_count=1):
    """Return the bounded render scale and limits for one page of a focused request."""
    if not all(math.isfinite(v) and v > 0 for v in (width, height)):
        raise ValueError("invalid page dimensions")
    max_pixels = min(PDF_RENDER_MAX_PIXELS, PDF_RENDER_TOTAL_PIXELS // max(1, page_count))
    scale = min(PDF_RENDER_MAX_SCALE, PDF_RENDER_MAX_EDGE / width,
                PDF_RENDER_MAX_EDGE / height, math.sqrt(max_pixels / (width * height)))
    return scale, {"format": "png", "scale": scale, "max_edge": PDF_RENDER_MAX_EDGE,
                   "max_pixels": max_pixels}
