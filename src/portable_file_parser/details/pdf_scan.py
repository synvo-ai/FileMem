"""No-model scan heuristics adapted from DocumentAI's scanned_check.py."""


def _union_area(rectangles):
    xs = sorted({x for rectangle in rectangles for x in (rectangle[0], rectangle[2])})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((y0, y1) for x0, y0, x1, y1 in rectangles if x0 < right and x1 > left)
        end = float("-inf")
        for start, stop in intervals:
            area += (right - left) * max(0, stop - max(start, end))
            end = max(end, stop)
    return area


def classify_page(page, text_dict, max_images=10000):
    import fitz
    reasons, errors = [], []
    glyphless = any("GlyphlessFont" in span.get("font", "") for block in text_dict.get("blocks", []) for line in block.get("lines", []) for span in line.get("spans", []))
    try:
        glyphless |= any("GlyphlessFont" in str(font[3:5]) for font in page.get_fonts())
    except Exception as exc:
        errors.append(f"font inspection: {type(exc).__name__}")
    rectangles = []
    max_images = min(max_images, 256)  # Bound the union sweep for pathological pages.
    complete = True
    try:
        info = page.get_image_info()
        complete = len(info) <= max_images
        for image in info[:max_images]:
            rect = fitz.Rect(image["bbox"])
            if getattr(page, "rotation", 0):
                rect = rect * page.rotation_matrix
            rect = rect & page.rect
            if not rect.is_empty:
                rectangles.append(tuple(rect))
    except Exception as exc:
        complete = False
        errors.append(f"image inspection: {type(exc).__name__}")
    area = abs(page.rect)
    coverage = min(1.0, _union_area(rectangles) / area) if area else 0.0
    if glyphless:
        reasons.append("glyphless_ocr_font")
    if coverage >= 0.85:
        reasons.append("image_coverage_at_least_85_percent")
    result = {"is_scanned": bool(reasons), "method": "glyphless_font_or_image_union_coverage", "reasons": reasons,
              "image_coverage_ratio": round(coverage, 6), "threshold": 0.85,
              "inspection_complete": complete and not errors, "heuristic": True}
    if errors:
        result["errors"] = errors
    return result
