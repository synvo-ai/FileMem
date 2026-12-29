from __future__ import annotations

from pathlib import Path
from typing import Any

from portable_file_parser.details.docx_details import inspect_docx_package, paginate_mammoth_html
from portable_file_parser.external import ExternalToolError, office_to_pdf
from portable_file_parser.models import Limits
from portable_file_parser.utils import html_table, json_safe, relative_path


def _font(run: Any) -> dict[str, Any]:
    font = run.font
    try:
        color = font.color.rgb
    except (AttributeError, ValueError):
        color = None
    highlight = getattr(font, "highlight_color", None)
    return {
        "name": font.name,
        "size_pt": font.size.pt if font.size is not None else None,
        "bold": font.bold,
        "italic": font.italic,
        "underline": bool(font.underline) if font.underline is not None else None,
        "color": str(color) if color is not None else None,
        "highlight": getattr(highlight, "name", None) if highlight is not None else None,
    }


def _paragraph_payload(paragraph: Any) -> dict[str, Any]:
    return {
        "text": paragraph.text,
        "style": paragraph.style.name if paragraph.style else None,
        "runs": [{"text": run.text, "font": _font(run)} for run in paragraph.runs],
    }


def _table_payload(table: Any, index: int | None = None) -> dict[str, Any]:
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    payload = {"rows": rows, "html": html_table(rows), "method": "native_docx_table"}
    if index is not None:
        payload["index"] = index
    return payload


def _container_payload(container: Any) -> dict[str, Any]:
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    blocks = []
    for child in container._element.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, container)
            blocks.append({"kind": "paragraph", **_paragraph_payload(paragraph)})
        elif child.tag == qn("w:tbl"):
            blocks.append({"kind": "table", **_table_payload(Table(child, container))})
    text = "\n".join(
        value for block in blocks
        if (value := block.get("text") or "\n".join(cell for row in block.get("rows", []) for cell in row))
    )
    return {"text": text, "blocks": blocks}


def _docx_headers_footers(document: Any) -> list[dict]:
    sections = []
    for index, section in enumerate(document.sections, 1):
        sections.append({
            "section": index,
            "headers": {
                "default": _container_payload(section.header),
                "first_page": _container_payload(section.first_page_header),
                "even_page": _container_payload(section.even_page_header),
            },
            "footers": {
                "default": _container_payload(section.footer),
                "first_page": _container_payload(section.first_page_footer),
                "even_page": _container_payload(section.even_page_footer),
            },
        })
    return sections


def parse_docx(path: Path, limits: Limits, derive_dir: Path | None = None, render_office: bool = False) -> tuple[dict, list[str], list[dict]]:
    try:
        from docx import Document
    except ImportError:
        return {}, ["python-docx is unavailable."], []
    document = Document(path)
    warnings = [
        "DOCX pages are inferred from explicit/rendered Word page-break markers; automatic layout pagination is unavailable.",
        "Tracked changes, comments and footnotes come from OOXML metadata; Mammoth provides accepted body semantics before Markdown conversion.",
    ]
    artifacts: list[dict] = []
    paragraphs = []
    for index, paragraph in enumerate(document.paragraphs[: limits.max_rows]):
        paragraphs.append({
            "index": index,
            **_paragraph_payload(paragraph),
            "image_marker_count": sum(len(run._element.xpath(".//w:drawing")) for run in paragraph.runs),
        })
    tables = []
    for index, table in enumerate(document.tables):
        tables.append(_table_payload(table, index))
    content: dict[str, Any] = {
        "paragraphs": paragraphs,
        "tables": tables,
        "inline_shape_count": len(document.inline_shapes),
        "sections": _docx_headers_footers(document),
        "core_properties": {
            key: json_safe(getattr(document.core_properties, key))
            for key in ("title", "subject", "author", "keywords", "comments", "created", "modified", "last_modified_by")
        },
    }
    details = inspect_docx_package(path, limits.max_archive_members, limits.max_pages, limits.max_rows)
    content["pagination"] = details["pagination"]
    content["tracked_changes"] = details["revisions"]
    content["comment_threads"] = details["comments"]
    content["footnotes"] = details["footnotes"]
    native_runs = [run for page in details["page_typography"] for run in page["runs"]]
    native_runs += details["part_typography"]
    coverage = details["typography_coverage"]
    if coverage["truncated"]:
        warnings.append("DOCX typography runs were truncated by configured limits; omitted runs are not represented.")
    content["native_typography"] = {
        "kind": "native_docx_typography",
        "scope": ("bounded OOXML runs from body, headers, footers, footnotes and endnotes; font chosen per code point "
                  "from the ascii/hAnsi/eastAsia/cs rFonts slot (cs uses szCs); no w:hint, substitution, "
                  "glyph fallback or layout pagination"),
        "limits": {"max_inferred_pages": limits.max_pages, "max_runs": limits.max_rows},
        "coverage": coverage,
        "runs": native_runs,
        "font_families": sorted({run["font"]["name"] for run in native_runs if run["font"]["name"]}),
        "font_sizes_pt": sorted({run["font"]["size_pt"] for run in native_runs
                                 if isinstance(run["font"]["size_pt"], (int, float))}),
        "unknown_font_runs": sum(run["font"]["name"] is None for run in native_runs),
        "unknown_size_runs": sum(run["font"]["size_pt"] is None for run in native_runs),
    }
    try:
        import mammoth

        image_number = 0

        @mammoth.images.img_element
        def image_marker(image: Any) -> dict[str, str]:
            nonlocal image_number
            image_number += 1
            return {
                "src": f"embedded-image://{image_number}",
                "data-content-type": image.content_type,
            }

        with path.open("rb") as stream:
            converted = mammoth.convert_to_html(stream, convert_image=image_marker)
        content["semantic_html"] = converted.value
        content["pages"] = paginate_mammoth_html(
            converted.value,
            details["pagination"]["page_starts"],
            limits.max_pages,
        )
        typography = {item["page"]: item for item in details["page_typography"]}
        for page in content["pages"]:
            page_details = typography.get(page["page"], {})
            page["runs"] = page_details.get("runs", [])
            page["font_summary"] = page_details.get("font_summary", [])
        content["page_count"] = len(content["pages"])
        content["semantic_markdown"] = "\n\n".join(page["markdown"] for page in content["pages"] if page["markdown"])
        content["mammoth_messages"] = [
            {"type": getattr(item, "type", None), "message": getattr(item, "message", str(item))}
            for item in converted.messages
        ]
        if image_number:
            content["semantic_image_marker_count"] = image_number
        if len(details["pagination"]["page_starts"]) > limits.max_pages:
            warnings.append("DOCX inferred pages were truncated by configured limits.")
        if any(not page["html"] for page in content["pages"]):
            warnings.append("At least one inferred DOCX page has no Mammoth HTML block; blank pages or block-index drift may be present.")
    except ImportError:
        warnings.append("Mammoth is unavailable; semantic HTML was skipped.")
    except Exception as exc:
        warnings.append(f"Mammoth semantic HTML failed: {type(exc).__name__}: {exc}")
    if "pages" not in content:
        content["pages"] = [
            {
                "page": item["page"], "html": "", "markdown": "", "text": "",
                "runs": item["runs"], "font_summary": item["font_summary"],
                "method": "OOXML typography only; Mammoth semantic conversion unavailable",
            }
            for item in details["page_typography"]
        ]
        content["page_count"] = len(content["pages"])
    if content["tracked_changes"]:
        accepted = sum(item["accepted_view_effect"] == "included" for item in content["tracked_changes"])
        excluded = sum(item["accepted_view_effect"] == "excluded" for item in content["tracked_changes"])
        format_only = sum(item["accepted_view_effect"] == "format_only" for item in content["tracked_changes"])
        content["revision_summary"] = {
            "count": len(content["tracked_changes"]),
            "included_in_accepted_html": accepted,
            "excluded_from_accepted_html": excluded,
            "format_only": format_only,
        }
    if content["comment_threads"]:
        content["comment_summary"] = {
            "thread_count": len(content["comment_threads"]),
            "comment_count": sum(len(thread["comments"]) for thread in content["comment_threads"]),
        }
    if content["footnotes"]:
        content["footnote_summary"] = {
            "count": len(content["footnotes"]),
            "referenced_count": sum(bool(note["references"]) for note in content["footnotes"]),
        }
    if render_office and derive_dir is not None:
        try:
            pdf = office_to_pdf(path, derive_dir / f"{path.stem}.rendered.pdf")
            content["rendered_pdf"] = relative_path(pdf)
            artifacts.append({"kind": "rendered_pdf", "path": relative_path(pdf), "renderer": "libreoffice"})
            warnings.append("Rendered pagination uses LibreOffice and may differ from Microsoft Word.")
        except ExternalToolError as exc:
            warnings.append(str(exc))
    return content, warnings, artifacts


def _pptx_text_frame(frame: Any) -> list[dict]:
    paragraphs = []
    for paragraph in frame.paragraphs:
        paragraphs.append({
            "text": paragraph.text,
            "level": paragraph.level,
            "runs": [{"text": run.text, "font": _font(run)} for run in paragraph.runs],
        })
    return paragraphs


def _slide_shapes(shapes, parents=(), transforms=()):
    for index, shape in enumerate(shapes):
        path = (*parents, index)
        yield shape, path, transforms
        if hasattr(shape, "shapes"):
            group = {"shape_path": list(path), "bbox_emu": [shape.left, shape.top, shape.width, shape.height], "rotation_degrees": shape.rotation}
            xfrm = shape._element.grpSpPr.xfrm
            if xfrm is not None:
                for name in ("off", "ext", "chOff", "chExt"):
                    node = getattr(xfrm, name, None)
                    if node is not None:
                        group[name] = dict(node.attrib)
            yield from _slide_shapes(shape.shapes, path, (*transforms, group))


def parse_pptx(path: Path, limits: Limits, derive_dir: Path | None = None, render_office: bool = False, image_handler=None) -> tuple[dict, list[str], list[dict]]:
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
    except ImportError:
        return {}, ["python-pptx is unavailable."], []
    import zipfile
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > min(limits.max_archive_members, 2_000):
            raise ValueError("PPTX archive member count exceeds configured limit.")
        if len({entry.filename for entry in entries}) != len(entries):
            raise ValueError("PPTX archive contains duplicate member names.")
        total_expanded = 0
        for entry in entries:
            name = entry.filename
            if name.startswith("/") or ".." in name.split("/") or "\\" in name:
                raise ValueError("PPTX archive contains an unsafe member path.")
            total_expanded += entry.file_size
            # The ratio test only applies above a size floor: small, legitimately
            # redundant parts (uncompressed WMF/EMF/BMP bitmaps) compress >200x.
            # The aggregate cap below still bounds total expansion.
            if (
                total_expanded > 64 * 1024 * 1024
                or (entry.file_size > limits.archive_ratio_floor_bytes
                    and entry.file_size > max(1, entry.compress_size) * limits.max_archive_compression_ratio)
            ):
                raise ValueError("PPTX archive exceeds configured expansion limits.")
    presentation = Presentation(path)
    from portable_file_parser.details.slide_review import comments_by_slide
    slide_comments, comment_warnings = comments_by_slide(path, limits.max_cells)
    warnings = ["Slide typography resolves stored defaults/theme where available; declared transition/effect names are listed without simulating playback or rendering."]
    warnings.extend(comment_warnings)
    artifacts: list[dict] = []
    slides = []
    embedded = []
    for slide_index, slide in enumerate(presentation.slides, 1):
        if slide_index > limits.max_pages:
            warnings.append("Slides were truncated by configured limits.")
            break
        shapes = []
        for shape_index, (shape, shape_path, groups) in enumerate(_slide_shapes(slide.shapes)):
            if shape_index >= limits.max_cells:
                warnings.append(f"Slide {slide_index} shapes truncated by max_cells.")
                break
            item: dict[str, Any] = {
                "index": shape_index,
                "name": shape.name,
                "shape_type": str(shape.shape_type),
                "bbox_emu": [shape.left, shape.top, shape.width, shape.height],
                "shape_path": list(shape_path),
            }
            if getattr(shape, "has_text_frame", False):
                item["paragraphs"] = _pptx_text_frame(shape.text_frame)
            if getattr(shape, "has_table", False):
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                item["table"] = {"rows": rows, "html": html_table(rows), "method": "native_pptx_table"}
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    image = shape.image
                    image_blob = image.blob
                    image_name = image.filename
                    item["image"] = {
                        "filename": image_name,
                        "content_type": image.content_type,
                        "size": len(image_blob),
                        "available": True,
                    }
                except Exception:
                    # Broken/internal relationship metadata must not discard the
                    # whole presentation's recoverable text and native units.
                    item["image"] = {"available": False, "reason": "relationship_unavailable"}
                    warnings.append(
                        f"Slide {slide_index} embedded image relationship unavailable; "
                        "the visual asset was omitted while other slide content was preserved."
                    )
                else:
                    if image_handler is not None:
                        try:
                            placement = {"kind": "slide_image", "slide": slide_index, "shape_index": shape_index, "shape_path": list(shape_path), "bbox_emu": item["bbox_emu"], "coordinate_system": "parent_group_local_emu" if groups else "slide_top_left_emu", "rotation_degrees": shape.rotation, "group_transforms": list(groups), "crop": {side: getattr(shape, f"crop_{side}") for side in ("left", "top", "right", "bottom")}}
                            child = image_handler(image_blob, image_name, placement)
                            embedded.append(child)
                            item["image"]["attachment_path"] = child["path"]
                        except Exception:
                            item["image"]["attachment_error"] = True
                            warnings.append(
                                f"Slide {slide_index} embedded image processing failed; "
                                "the visual asset was omitted while other slide content was preserved."
                            )
            shapes.append(item)
        notes = None
        if slide.has_notes_slide:
            notes_frame = slide.notes_slide.notes_text_frame
            notes = notes_frame.text if notes_frame is not None else None
        xml = slide.element.xml
        from portable_file_parser.details.pptx_details import slide_style_summary
        style_summary = slide_style_summary(slide, [shape for shape, _, _ in _slide_shapes(slide.shapes)][:limits.max_cells])
        slides.append({
            **style_summary,
            "slide": slide_index,
            "shapes": shapes,
            "notes": notes,
            "comments": slide_comments.get(str(slide.part.partname).lstrip("/"), []),
            "has_transition_xml": "<p:transition" in xml,
            "has_timing_xml": "<p:timing" in xml,
        })
    content: dict[str, Any] = {
        "slide_count": len(presentation.slides),
        "slide_size_emu": [presentation.slide_width, presentation.slide_height],
        "slides": slides,
        "embedded_attachments": embedded,
    }
    if render_office and derive_dir is not None:
        try:
            pdf = office_to_pdf(path, derive_dir / f"{path.stem}.rendered.pdf")
            content["rendered_pdf"] = relative_path(pdf)
            artifacts.append({"kind": "rendered_pdf", "path": relative_path(pdf), "renderer": "libreoffice"})
        except ExternalToolError as exc:
            warnings.append(str(exc))
    return content, warnings, artifacts


def _cell_payload(cell: Any, cached_cell: Any | None) -> dict[str, Any]:
    font = cell.font
    return {
        "coordinate": cell.coordinate,
        "value": json_safe(cell.value),
        "formula": cell.value if cell.data_type == "f" else None,
        "cached_value": json_safe(cached_cell.value) if cached_cell is not None else None,
        "data_type": cell.data_type,
        "number_format": cell.number_format,
        "style_id": cell.style_id,
        "comment": {"author": cell.comment.author, "text": cell.comment.text} if getattr(cell, "comment", None) else None,
        "font": {
            "name": font.name,
            "size_pt": font.sz,
            "bold": font.b,
            "italic": font.i,
            "color": font.color.rgb if font.color is not None and font.color.type == "rgb" else None,
        },
    }


def parse_xlsx(path: Path, limits: Limits, image_handler=None) -> tuple[dict, list[str]]:
    try:
        from openpyxl import load_workbook
    except ImportError:
        return {}, ["openpyxl is unavailable."]
    workbook = load_workbook(path, data_only=False, read_only=False, keep_links=False)
    cached = load_workbook(path, data_only=True, read_only=False, keep_links=False)
    warnings = ["Formula cached values are producer-supplied; openpyxl does not calculate formulas."]
    sheets = []
    cell_count = 0
    embedded = []
    try:
        for sheet in workbook.worksheets:
            cached_sheet = cached[sheet.title]
            rows = []
            html_rows = []
            for row in sheet.iter_rows():
                if cell_count >= limits.max_cells or len(rows) >= limits.max_rows:
                    warnings.append(f"Sheet {sheet.title} was truncated by configured limits.")
                    break
                values = []
                cells = []
                for cell in row:
                    if cell_count >= limits.max_cells:
                        warnings.append(f"Sheet {sheet.title} was truncated by configured cell limits.")
                        break
                    cells.append(_cell_payload(cell, cached_sheet[cell.coordinate]))
                    values.append(cell.value)
                    cell_count += 1
                rows.append(cells)
                html_rows.append(values)
            images = []
            for image in getattr(sheet, "_images", []):
                anchor = getattr(image, "anchor", None)
                marker = getattr(anchor, "_from", None)
                images.append({
                    "format": getattr(image, "format", None),
                    "width": getattr(image, "width", None),
                    "height": getattr(image, "height", None),
                    "anchor": {"row": marker.row + 1, "column": marker.col + 1} if marker is not None else None,
                })
                placement = {"kind": "sheet_image", "sheet": sheet.title, "coordinate_system": "sheet_cell_1_based_offsets_emu", "anchor_type": type(anchor).__name__}
                if marker is not None:
                    placement["from"] = {"row": marker.row + 1, "column": marker.col + 1, "offset_x_emu": marker.colOff, "offset_y_emu": marker.rowOff}
                end = getattr(anchor, "to", None)
                if end is not None:
                    placement["to"] = {"row": end.row + 1, "column": end.col + 1, "offset_x_emu": end.colOff, "offset_y_emu": end.rowOff}
                for key in ("pos", "ext"):
                    value = getattr(anchor, key, None)
                    if value is not None:
                        placement[key] = {name: getattr(value, name) for name in (("x", "y") if key == "pos" else ("cx", "cy"))}
                images[-1]["placement"] = placement
                if image_handler is not None:
                    child = image_handler(image._data(), f"image-{len(embedded) + 1}.{image.format}", placement)
                    embedded.append(child)
                    images[-1]["attachment_path"] = child["path"]
            sheets.append({
                "title": sheet.title,
                "dimensions": sheet.calculate_dimension(),
                "rows": rows,
                "html": html_table(html_rows),
                "merged_ranges": [str(item) for item in sheet.merged_cells.ranges],
                "tables": [{"name": table.name, "ref": table.ref} for table in sheet.tables.values()],
                "images": images,
                "image_count": len(images),
                "chart_count": len(getattr(sheet, "_charts", [])),
                "charts": [{"type": type(chart).__name__, "anchor": {"row": chart.anchor._from.row + 1, "column": chart.anchor._from.col + 1} if hasattr(chart.anchor, "_from") else None} for chart in getattr(sheet, "_charts", [])],
            })
    finally:
        workbook.close()
        cached.close()
    return {"sheets": sheets, "embedded_attachments": embedded}, warnings
