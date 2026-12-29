"""Trusted query-family identities, independent of actual query/cache identity.

A family identifies a versioned producer request contract. It grants no capability
without an exact empirical registry cell. The actual query and locus remain bound
to observation identity and reuse checks. Families never come from source/model data.
"""

_QUERY_FAMILIES = {
    ("builtin.pdf.visual.joint_query", "visual_query"): "pdf-joint-pages-visible-query:v1",
    ("builtin.pdf.visual.query", "visual_query"): "pdf-page-visible-query:v1",
    ("builtin.vision.inspect", "image_table_detail"): "source-located-table-region-query:v1",
    ("builtin.vision.inspect", "image_query"): "whole-image-visible-query:v1",
    ("builtin.vision.inspect", "pdf_page_query"): "pdf-page-inspect-query:v1",
    ("builtin.vision.inspect", "image_region_query"): "image-region-visible-query:v1",
    ("builtin.vision.inspect", "attachment_query"): "eml-attachment-visible-query:v1",
    ("builtin.vision.portable_video.query", "query"): "video-interval-visible-query:v1",
}


def query_contract(extractor, representation):
    """Return the trusted contract, or None for an unsupported request family."""
    return _QUERY_FAMILIES.get((extractor, representation))
