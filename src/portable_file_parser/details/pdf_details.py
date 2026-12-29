"""PDF review metadata; signature discovery does not perform cryptographic validation."""


def page_review(page, limit):
    annotations, signatures, fields = [], [], []
    warnings = []
    for index, annotation in enumerate(page.annots() or ()):
        if index >= limit:
            warnings.append("Page annotations truncated by configured limits.")
            break
        info = annotation.info or {}
        vertices = annotation.vertices
        selected = []
        if annotation.type[1] in {"Highlight", "Underline", "StrikeOut", "Squiggly"} and vertices:
            import fitz
            for offset in range(0, len(vertices), 4):
                quad = fitz.Quad(vertices[offset:offset + 4])
                selected.append(page.get_textbox(quad.rect).strip())
        item = {
            "id": info.get("id") or str(annotation.xref), "xref": annotation.xref,
            "type": annotation.type[1], "author": info.get("title"),
            "text": info.get("content"), "subject": info.get("subject"),
            "created": info.get("creationDate"), "modified": info.get("modDate"),
            "bbox": list(annotation.rect), "vertices": vertices,
            "colors": annotation.colors, "opacity": annotation.opacity,
            "reply_to_xref": getattr(annotation, "irt_xref", 0) or None,
            "selected_text": "\n".join(filter(None, selected)) or None,
        }
        annotations.append({key: value for key, value in item.items() if value is not None})
    for index, widget in enumerate(page.widgets() or ()):
        if index >= limit:
            warnings.append("Page form fields truncated by configured limits.")
            break
        item = {"name": widget.field_name, "type": widget.field_type_string,
                "value": widget.field_value, "bbox": list(widget.rect), "xref": widget.xref}
        if widget.field_type_string == "Signature":
            item.update(is_signed=bool(getattr(widget, "is_signed", False)), validation="not_performed")
            for key, label in (("Name", "signer"), ("M", "signing_time"), ("Reason", "reason"), ("Location", "location"), ("SubFilter", "subfilter"), ("ByteRange", "byte_range")):
                kind, value = page.parent.xref_get_key(widget.xref, f"V/{key}")
                if kind != "null":
                    item[label] = value
            signatures.append(item)
        else:
            fields.append(item)
    return {"annotations": annotations, "signatures": signatures, "form_fields": fields}, warnings


def page_content(page):
    result = {"page": page["page"], "content": page.get("text", ""),
              "is_scanned": page["scan_classification"]["is_scanned"],
              "scan_classification": page["scan_classification"]}
    for key in ("annotations", "signatures", "form_fields", "images"):
        if page.get(key):
            result[key] = page[key]
    if page.get("tables"):
        from portable_file_parser.utils import html_table
        result["tables"] = [{"content": html_table(table["rows"]), "bbox": table["bbox"], "method": table["method"]} for table in page["tables"]]
    return result
