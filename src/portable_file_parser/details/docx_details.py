from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from portable_file_parser.views.docx_markdown import mammoth_html_to_markdown

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
W15 = "http://schemas.microsoft.com/office/word/2012/wordml"
DOCUMENT = "word/document.xml"
COMMENTS = "word/comments.xml"
COMMENTS_EXTENDED = "word/commentsExtended.xml"
FOOTNOTES = "word/footnotes.xml"
STYLES = "word/styles.xml"
THEME = "word/theme/theme1.xml"
REVISION_TYPES = {
    "ins": ("insertion", "included"),
    "del": ("deletion", "excluded"),
    "moveFrom": ("move_from", "excluded"),
    "moveTo": ("move_to", "included"),
    "pPrChange": ("paragraph_format", "format_only"),
    "rPrChange": ("run_format", "format_only"),
    "tblPrChange": ("table_format", "format_only"),
    "trPrChange": ("table_row_format", "format_only"),
    "tcPrChange": ("table_cell_format", "format_only"),
    "sectPrChange": ("section_format", "format_only"),
    "numberingChange": ("numbering", "format_only"),
}


def _tag(name: str) -> str:
    return f"{{{W}}}{name}"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _attr(element: ET.Element, namespace: str, name: str) -> str | None:
    return element.get(f"{{{namespace}}}{name}")


def _text(element: ET.Element, *, accepted_only: bool = False, deleted: bool = False) -> str:
    name = _local(element.tag)
    deleted = deleted or name in {"del", "moveFrom"}
    if name in {"t", "delText"}:
        return "" if accepted_only and deleted else (element.text or "")
    if name == "tab":
        return "\t"
    if name in {"br", "cr"}:
        return "\n"
    return "".join(_text(child, accepted_only=accepted_only, deleted=deleted) for child in element)


def _has_page_break(element: ET.Element) -> bool:
    return _local(element.tag) == "lastRenderedPageBreak" or (
        _local(element.tag) == "br" and _attr(element, W, "type") == "page"
    )


def _page_break_before(paragraph: ET.Element) -> bool:
    page_break = paragraph.find(f"./{_tag('pPr')}/{_tag('pageBreakBefore')}")
    return page_break is not None and _attr(page_break, W, "val") not in {"0", "false", "False"}


def _toggle_value(element: ET.Element) -> bool:
    return _attr(element, W, "val") not in {"0", "false", "False", "off", "none"}


def _format_properties(element: ET.Element | None) -> dict:
    if element is None:
        return {}
    properties = {}
    for child in element:
        name = _local(child.tag)
        if name.endswith("Change"):
            continue
        if name in {"b", "i", "strike", "caps", "smallCaps"}:
            properties[name] = _toggle_value(child)
        elif name == "u":
            properties["underline"] = _attr(child, W, "val") or "single"
        elif name == "highlight":
            properties["highlight"] = _attr(child, W, "val")
        elif name == "shd":
            properties["shading"] = _attr(child, W, "fill")
        elif name == "color":
            properties["color"] = _attr(child, W, "val")
        elif name == "sz":
            value = _attr(child, W, "val")
            try:
                properties["size_pt"] = int(value) / 2 if value is not None else None
            except ValueError:
                properties["size_pt"] = value
        elif name == "rFonts":
            for slot, theme_slot in (("ascii", "asciiTheme"), ("hAnsi", "hAnsiTheme"),
                                     ("eastAsia", "eastAsiaTheme"), ("cs", "cstheme")):
                font, font_theme = _attr(child, W, slot), _attr(child, W, theme_slot)
                if not font and not font_theme:
                    continue
                if font_theme:
                    properties["font_theme"] = font_theme
                else:
                    properties["font"] = font
                break
        elif name in {"rStyle", "pStyle", "jc", "vertAlign"}:
            properties[name] = _attr(child, W, "val")
    return {key: value for key, value in properties.items() if value is not None}


FONT_SLOTS = (("ascii", "asciiTheme"), ("hAnsi", "hAnsiTheme"),
              ("eastAsia", "eastAsiaTheme"), ("cs", "cstheme"))
PART_PATTERN = re.compile(r"word/(?:header\d*|footer\d*|footnotes|endnotes)\.xml")


def _script_properties(element: ET.Element | None) -> dict:
    """Per-script rFonts slots, complex-script size and script-forcing toggles of one rPr.

    Within one element a slot's theme attribute takes precedence over its explicit
    name; slots are independent, so an East Asian theme never replaces ASCII.
    """
    properties: dict = {"slots": {}}
    if element is None:
        return properties
    for child in element:
        name = _local(child.tag)
        if name == "rFonts":
            for slot, theme_slot in FONT_SLOTS:
                font, theme = _attr(child, W, slot), _attr(child, W, theme_slot)
                if theme:
                    properties["slots"][slot] = ("theme", theme)
                elif font:
                    properties["slots"][slot] = ("font", font)
        elif name == "szCs":
            value = _attr(child, W, "val")
            try:
                properties["size_cs_pt"] = int(value) / 2 if value is not None else None
            except ValueError:
                properties["size_cs_pt"] = None
        elif name in {"rtl", "cs"}:
            properties[name] = _toggle_value(child)
    return properties


def _script_slot(character: str) -> str:
    """Map one code point to the rFonts slot Word uses for it (w:hint is not modelled)."""
    code = ord(character)
    if code < 0x80:
        return "ascii"
    if (0x0590 <= code <= 0x08FF or 0x0900 <= code <= 0x0EFF
            or 0xFB1D <= code <= 0xFDFF or 0xFE70 <= code <= 0xFEFF):
        return "cs"
    if (0x1100 <= code <= 0x11FF or 0x2E80 <= code <= 0x9FFF or 0xA960 <= code <= 0xA97F
            or 0xAC00 <= code <= 0xD7FF or 0xF900 <= code <= 0xFAFF or 0xFE30 <= code <= 0xFE4F
            or 0xFF00 <= code <= 0xFFEF or code >= 0x20000):
        return "eastAsia"
    return "hAnsi"


def _script_segments(text: str, force_cs: bool) -> list[tuple[str, str]]:
    """Split text into maximal same-slot segments; neutral characters join their neighbour."""
    if force_cs:
        return [("cs", text)] if text else []
    segments: list[list] = []
    pending = ""
    for character in text:
        if not character.isalpha():
            if segments:
                segments[-1][1] += character
            else:
                pending += character
            continue
        slot = _script_slot(character)
        if segments and segments[-1][0] == slot:
            segments[-1][1] += character
        else:
            segments.append([slot, pending + character])
            pending = ""
    if pending:
        segments.append([_script_slot(pending[0]), pending])
    return [(slot, value) for slot, value in segments]


def _theme_fonts(archive: zipfile.ZipFile) -> dict[str, str]:
    if THEME not in archive.namelist():
        return {}
    root = ET.fromstring(archive.read(THEME))
    fonts = {}
    for group in root.iter():
        kind = _local(group.tag)
        if kind not in {"majorFont", "minorFont"}:
            continue
        prefix = "major" if kind == "majorFont" else "minor"
        for child in group:
            child_kind = _local(child.tag)
            typeface = child.get("typeface")
            if child_kind == "latin" and typeface:
                fonts[f"{prefix}Ascii"] = typeface
                fonts[f"{prefix}HAnsi"] = typeface
            elif child_kind == "ea" and typeface:
                fonts[f"{prefix}EastAsia"] = typeface
            elif child_kind == "cs" and typeface:
                fonts[f"{prefix}Bidi"] = typeface
    return fonts


def _merge_font_properties(base: dict, properties: dict) -> dict:
    merged = dict(base)
    if "font_theme" in properties:
        merged.pop("font", None)
    elif "font" in properties:
        merged.pop("font_theme", None)
    return {**merged, **properties}


def _style_fonts(archive: zipfile.ZipFile) -> tuple[dict, dict[str, dict], dict[str, str], str | None, dict, dict]:
    if STYLES not in archive.namelist():
        return {}, {}, _theme_fonts(archive), None, _script_properties(None), {}
    root = ET.fromstring(archive.read(STYLES))
    default_rpr = root.find(f".//{_tag('docDefaults')}/{_tag('rPrDefault')}/{_tag('rPr')}")
    defaults = _format_properties(default_rpr)
    script_defaults = _script_properties(default_rpr)
    styles = {}
    default_paragraph = None
    for style in root.findall(f".//{_tag('style')}"):
        style_id = _attr(style, W, "styleId")
        if not style_id:
            continue
        if (_attr(style, W, "type") == "paragraph"
                and _attr(style, W, "default") in {"1", "true", "on"}):
            default_paragraph = style_id
        based_on = style.find(f"./{_tag('basedOn')}")
        styles[style_id] = {
            "based_on": _attr(based_on, W, "val") if based_on is not None else None,
            "properties": _format_properties(style.find(f"./{_tag('rPr')}")),
            "script": _script_properties(style.find(f"./{_tag('rPr')}")),
        }

    resolved: dict[str, dict] = {}

    def resolve(style_id: str, active: set[str] | None = None) -> dict:
        if style_id in resolved:
            return resolved[style_id]
        active = set(active or ())
        if style_id in active or style_id not in styles:
            return {}
        active.add(style_id)
        style = styles[style_id]
        properties = resolve(style["based_on"], active) if style["based_on"] else {}
        resolved[style_id] = _merge_font_properties(properties, style["properties"])
        return resolved[style_id]

    for style_id in styles:
        resolve(style_id)

    def chain(style_id: str) -> list[dict]:
        ordered, seen = [], set()
        while style_id and style_id in styles and style_id not in seen:
            seen.add(style_id)
            ordered.append(styles[style_id]["script"])
            style_id = styles[style_id]["based_on"]
        return list(reversed(ordered))

    script_styles = {style_id: chain(style_id) for style_id in styles}
    return defaults, resolved, _theme_fonts(archive), default_paragraph, script_defaults, script_styles


def _page_typography(root: ET.Element, archive: zipfile.ZipFile, max_pages: int, max_runs: int,
                     parts: tuple[tuple[str, ET.Element], ...] = ()) -> tuple[list[dict], list[dict], dict]:
    defaults, styles, theme_fonts, default_paragraph, script_defaults, script_styles = _style_fonts(archive)
    page = 1
    max_page = 1
    paragraph_index = -1
    run_count = 0
    omitted = 0
    current_part = DOCUMENT
    pages: dict[int, list[dict]] = defaultdict(list)
    part_runs: list[dict] = []

    def next_page() -> None:
        nonlocal page, max_page
        if current_part != DOCUMENT:
            return
        page += 1
        max_page = max(max_page, page)

    def effective_font(run: ET.Element, paragraph_style: str | None) -> dict:
        rpr = run.find(f"./{_tag('rPr')}")
        direct = _format_properties(rpr)
        character_style = direct.get("rStyle")
        effective = {}
        sources = {}
        layers = [("doc_defaults", defaults)]
        script_layers = [("doc_defaults", script_defaults)]
        if paragraph_style:
            layers.append((f"paragraph_style:{paragraph_style}", styles.get(paragraph_style, {})))
            script_layers += [(f"paragraph_style:{paragraph_style}", item)
                              for item in script_styles.get(paragraph_style, [])]
        if character_style:
            layers.append((f"character_style:{character_style}", styles.get(character_style, {})))
            script_layers += [(f"character_style:{character_style}", item)
                              for item in script_styles.get(character_style, [])]
        layers.append(("direct", direct))
        script_layers.append(("direct", _script_properties(rpr)))
        for source, properties in layers:
            for key, value in properties.items():
                if key not in {"rStyle", "pStyle", "font", "font_theme"}:
                    effective[key] = value
                    sources[key] = source
        slots: dict[str, tuple[str, tuple[str, str]]] = {}
        size_cs, size_cs_source, force_cs = None, None, False
        for source, properties in script_layers:
            for slot, value in properties["slots"].items():
                slots[slot] = (source, value)
            if "size_cs_pt" in properties:
                size_cs, size_cs_source = properties["size_cs_pt"], source
            if "rtl" in properties or "cs" in properties:
                force_cs = bool(properties.get("rtl")) or bool(properties.get("cs"))
        base = {
            "size_pt": effective.get("size_pt"),
            "bold": effective.get("b"),
            "italic": effective.get("i"),
            "underline": effective.get("underline"),
            "strike": effective.get("strike"),
            "color": effective.get("color"),
            "highlight": effective.get("highlight"),
            "shading": effective.get("shading"),
        }

        def for_slot(slot: str) -> dict:
            name, name_source = None, None
            if slot in slots:
                source, (kind, value) = slots[slot]
                if kind == "theme":
                    name, name_source = theme_fonts.get(value), f"{source}:theme:{value}"
                else:
                    name, name_source = value, source
            size, size_source = base["size_pt"], sources.get("size_pt")
            if slot == "cs":
                size, size_source = size_cs, size_cs_source
            return {"name": name, **base, "size_pt": size, "script_slot": slot,
                    "source": {"name": name_source, "size_pt": size_source}}

        return {"for_slot": for_slot, "force_cs": force_cs}

    def process_run(run: ET.Element, paragraph_style: str | None) -> None:
        resolved = effective_font(run, paragraph_style)
        buffer: list[str] = []

        def flush() -> None:
            nonlocal run_count, omitted
            text = "".join(buffer)
            buffer.clear()
            for slot, segment in _script_segments(text, resolved["force_cs"]):
                if run_count >= max_runs or (current_part == DOCUMENT and page > max_pages):
                    omitted += 1
                    continue
                record = {
                    "text": segment,
                    "font": resolved["for_slot"](slot),
                    "paragraph_index": paragraph_index,
                    "paragraph_style": paragraph_style,
                }
                if current_part == DOCUMENT:
                    pages[page].append(record)
                else:
                    part_runs.append({**record, "part": current_part})
                run_count += 1

        def walk_run(element: ET.Element, deleted: bool = False) -> None:
            name = _local(element.tag)
            deleted = deleted or name in {"del", "moveFrom"}
            # Text-box paragraphs are visited as paragraphs in their own right.
            if deleted or name in {"rPr", "txbxContent", "Fallback"}:
                return
            if name in {"t", "delText"}:
                buffer.append(element.text or "")
                return
            if name == "tab":
                buffer.append("\t")
                return
            if _has_page_break(element):
                flush()
                next_page()
                return
            if name in {"br", "cr"}:
                buffer.append("\n")
                return
            for child in element:
                walk_run(child, deleted)

        walk_run(run)
        flush()

    def walk_root(part_root: ET.Element) -> None:
        nonlocal paragraph_index
        fallback = {paragraph for element in part_root.iter() if _local(element.tag) == "Fallback"
                    for paragraph in element.iter(_tag("p"))}
        for paragraph in part_root.iter(_tag("p")):
            if paragraph in fallback:
                continue
            paragraph_index += 1
            if _page_break_before(paragraph):
                next_page()
            p_style = paragraph.find(f"./{_tag('pPr')}/{_tag('pStyle')}")
            paragraph_style = _attr(p_style, W, "val") if p_style is not None else default_paragraph

            def walk_paragraph(element: ET.Element, deleted: bool = False) -> None:
                name = _local(element.tag)
                deleted = deleted or name in {"del", "moveFrom"}
                if deleted or name in {"pPr", "delText", "txbxContent", "Fallback"}:
                    return
                if name == "p" and element is not paragraph:
                    return
                if name == "r":
                    process_run(element, paragraph_style)
                    return
                if _has_page_break(element):
                    next_page()
                    return
                for child in element:
                    walk_paragraph(child, deleted)

            walk_paragraph(paragraph)

    walk_root(root)
    for part_name, part_root in parts:
        current_part = part_name
        paragraph_index = -1
        walk_root(part_root)

    output = []
    for page_number in range(1, min(max_page, max_pages) + 1):
        runs = pages.get(page_number, [])
        groups: dict[tuple, dict] = {}
        for run in runs:
            font = run["font"]
            key = (
                font.get("name"), font.get("size_pt"), font.get("bold"), font.get("italic"),
                font.get("underline"), font.get("color"), font.get("highlight"),
            )
            if key not in groups:
                groups[key] = {
                    "font": {key_name: value for key_name, value in font.items() if key_name != "source"},
                    "run_count": 0,
                    "character_count": 0,
                }
            groups[key]["run_count"] += 1
            groups[key]["character_count"] += len(run["text"])
        output.append({"page": page_number, "runs": runs, "font_summary": list(groups.values())})
    coverage = {
        "parts": [DOCUMENT, *(name for name, _ in parts)],
        "runs_returned": run_count,
        "runs_omitted": omitted,
        "truncated": omitted > 0 or max_page > max_pages,
    }
    return output, part_runs, coverage


def _pagination(root: ET.Element) -> dict:
    body = root.find(f".//{_tag('body')}")
    if body is None:
        return {"page_starts": [0], "breaks": [], "method": "none"}
    page_starts = [0]
    breaks = []
    block_index = 0
    page = 1
    paragraph_index = -1
    for child in body:
        kind = _local(child.tag)
        if kind == "p":
            paragraph_index += 1
            visible = bool(_text(child, accepted_only=True).strip() or child.findall(f".//{_tag('drawing')}") or child.findall(f".//{_tag('pict')}"))
            if _page_break_before(child):
                if block_index not in page_starts:
                    page_starts.append(block_index)
                page += 1
                breaks.append({"kind": "page_break_before", "page": page, "paragraph_index": paragraph_index, "block_index": block_index})
            content_seen = False
            for node in child.iter():
                if _has_page_break(node):
                    start = block_index + (1 if content_seen and visible else 0)
                    if start not in page_starts:
                        page_starts.append(start)
                    page += 1
                    breaks.append({"kind": _local(node.tag), "page": page, "paragraph_index": paragraph_index, "block_index": start})
                elif _local(node.tag) in {"t", "drawing", "pict"} and ((node.text or "").strip() or _local(node.tag) != "t"):
                    content_seen = True
            if visible:
                block_index += 1
        elif kind == "tbl":
            for node in child.iter():
                if _has_page_break(node):
                    if block_index + 1 not in page_starts:
                        page_starts.append(block_index + 1)
                    page += 1
                    breaks.append({"kind": _local(node.tag), "page": page, "paragraph_index": None, "block_index": block_index + 1})
            block_index += 1
    return {
        "page_starts": sorted(page_starts),
        "breaks": breaks,
        "method": "OOXML explicit w:br[type=page], w:lastRenderedPageBreak and w:pageBreakBefore",
    }


def _revision_ledger(root: ET.Element, limit: int) -> list[dict]:
    revisions = []
    page = 1
    paragraph_index = -1

    def walk(element: ET.Element, parent_map: dict[ET.Element, ET.Element], paragraph: ET.Element) -> None:
        nonlocal page
        name = _local(element.tag)
        if name in REVISION_TYPES and len(revisions) < limit:
            change_type, accepted_effect = REVISION_TYPES[name]
            text = re.sub(r"\s+", " ", _text(element)).strip()
            revision = {
                "id": _attr(element, W, "id"),
                "type": change_type,
                "author": _attr(element, W, "author"),
                "date": _attr(element, W, "date"),
                "text": text,
                "page": page,
                "paragraph_index": paragraph_index,
                "accepted_view_effect": accepted_effect,
            }
            if accepted_effect == "format_only":
                properties = parent_map.get(element)
                target = parent_map.get(properties) if properties is not None else None
                if name == "rPrChange" and target is not None and _local(target.tag) == "r":
                    revision["text"] = re.sub(r"\s+", " ", _text(target, accepted_only=True)).strip()
                elif name == "pPrChange":
                    revision["text"] = re.sub(r"\s+", " ", _text(paragraph, accepted_only=True)).strip()
                before_container = next((child for child in element if _local(child.tag) in {"rPr", "pPr", "tblPr", "trPr", "tcPr", "sectPr", "numPr"}), None)
                before = _format_properties(before_container)
                after = _format_properties(properties)
                revision["format_before"] = before
                revision["format_after"] = after
                revision["format_delta"] = {
                    key: {"before": before.get(key), "after": after.get(key)}
                    for key in sorted(before.keys() | after.keys())
                    if before.get(key) != after.get(key)
                }
            revisions.append(revision)
        if _has_page_break(element):
            page += 1
        for child in element:
            walk(child, parent_map, paragraph)

    for paragraph in root.findall(f".//{_tag('p')}"):
        paragraph_index += 1
        if _page_break_before(paragraph):
            page += 1
        parent_map = {child: parent for parent in paragraph.iter() for child in parent}
        walk(paragraph, parent_map, paragraph)
    return revisions


def _read_comments(archive: zipfile.ZipFile) -> dict[str, dict]:
    if COMMENTS not in archive.namelist():
        return {}
    comments = {}
    root = ET.fromstring(archive.read(COMMENTS))
    for element in root.findall(f".//{_tag('comment')}"):
        comment_id = _attr(element, W, "id")
        if comment_id is None:
            continue
        para_ids = [value for paragraph in element.findall(f".//{_tag('p')}") if (value := _attr(paragraph, W14, "paraId"))]
        comments[comment_id] = {
            "id": comment_id,
            "author": _attr(element, W, "author"),
            "initials": _attr(element, W, "initials"),
            "date": _attr(element, W, "date"),
            "text": re.sub(r"\s+", " ", _text(element)).strip(),
            "parent_id": None,
            "done": None,
            "para_ids": para_ids,
        }
    if COMMENTS_EXTENDED in archive.namelist():
        by_para = {para_id: comment_id for comment_id, comment in comments.items() for para_id in comment["para_ids"]}
        extended = ET.fromstring(archive.read(COMMENTS_EXTENDED))
        for item in extended.findall(f".//{{{W15}}}commentEx"):
            comment_id = by_para.get(_attr(item, W15, "paraId") or "")
            if comment_id is None:
                continue
            comments[comment_id]["parent_id"] = by_para.get(_attr(item, W15, "paraIdParent") or "")
            done = _attr(item, W15, "done")
            if done is not None:
                comments[comment_id]["done"] = done in {"1", "true", "True"}
    return comments


def _comment_anchors(root: ET.Element) -> dict[str, dict]:
    state = {"page": 1, "paragraph": -1, "paragraph_offset": 0, "document_offset": 0, "active": {}, "anchors": {}}

    def position() -> dict:
        return {"page": state["page"], "paragraph_index": state["paragraph"],
                "paragraph_char_offset": state["paragraph_offset"], "document_char_offset": state["document_offset"]}

    def open_anchor(comment_id: str) -> None:
        anchor = state["anchors"].setdefault(comment_id, {"parts": [], "pages": set(), "start": None, "end": None})
        anchor["start"] = anchor["start"] or position()
        state["active"][comment_id] = True

    def close_anchor(comment_id: str) -> None:
        anchor = state["anchors"].setdefault(comment_id, {"parts": [], "pages": set(), "start": None, "end": None})
        anchor["start"] = anchor["start"] or position()
        anchor["end"] = position()
        state["active"].pop(comment_id, None)

    def append_text(value: str) -> None:
        for comment_id in list(state["active"]):
            state["anchors"][comment_id]["parts"].append(value)
            state["anchors"][comment_id]["pages"].add(state["page"])
        state["paragraph_offset"] += len(value)
        state["document_offset"] += len(value)

    def walk(element: ET.Element) -> None:
        name = _local(element.tag)
        if name == "commentRangeStart":
            if (comment_id := _attr(element, W, "id")) is not None:
                open_anchor(comment_id)
            return
        if name == "commentRangeEnd":
            if (comment_id := _attr(element, W, "id")) is not None:
                close_anchor(comment_id)
            return
        if name == "t":
            append_text(element.text or "")
            return
        if name == "tab":
            append_text("\t")
            return
        if _has_page_break(element):
            state["page"] += 1
            return
        if name in {"del", "moveFrom", "delText", "commentReference", "pPr", "rPr"}:
            return
        for child in element:
            walk(child)

    for paragraph in root.findall(f".//{_tag('p')}"):
        state["paragraph"] += 1
        state["paragraph_offset"] = 0
        if _page_break_before(paragraph):
            state["page"] += 1
        walk(paragraph)
        for comment_id in list(state["active"]):
            state["anchors"][comment_id]["parts"].append("\n")
        state["document_offset"] += 1
    for comment_id in list(state["active"]):
        close_anchor(comment_id)
    output = {}
    for comment_id, anchor in state["anchors"].items():
        pages = sorted(anchor["pages"]) or ([anchor["start"]["page"]] if anchor["start"] else [])
        output[comment_id] = {
            "text": "".join(anchor["parts"]).rstrip("\n"),
            "page": pages[0] if pages else None,
            "page_start": pages[0] if pages else None,
            "page_end": pages[-1] if pages else None,
            "pages": pages,
            "start": anchor["start"],
            "end": anchor["end"] or anchor["start"],
            "offset_base": "0-based, end-exclusive",
        }
    return output


def _comment_threads(comments: dict[str, dict], anchors: dict[str, dict], limit: int) -> list[dict]:
    children: dict[str, list[str]] = defaultdict(list)
    for comment_id, comment in comments.items():
        if comment["parent_id"] in comments:
            children[comment["parent_id"]].append(comment_id)
    roots = sorted((item for item in comments if comments[item]["parent_id"] not in comments), key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value))
    threads = []
    for root_id in roots[:limit]:
        ordered: list[tuple[str, int]] = []

        def visit(comment_id: str, depth: int) -> None:
            ordered.append((comment_id, depth))
            for child_id in sorted(children.get(comment_id, [])):
                visit(child_id, depth + 1)

        visit(root_id, 0)
        anchor = next((anchors[item] for item, _depth in ordered if item in anchors), None)
        threads.append({
            "thread_id": root_id,
            "commented_text": anchor["text"] if anchor else "",
            "page": anchor["page"] if anchor else None,
            "page_start": anchor["page_start"] if anchor else None,
            "page_end": anchor["page_end"] if anchor else None,
            "anchor": anchor,
            "comments": [
                {**{key: value for key, value in comments[item].items() if key != "para_ids"}, "reply_depth": depth}
                for item, depth in ordered
            ],
        })
    return threads


def _note_references(root: ET.Element) -> dict[str, list[dict]]:
    references: dict[str, list[dict]] = defaultdict(list)
    page = 1
    paragraph_index = -1
    reference_index = 0
    for paragraph in root.findall(f".//{_tag('p')}"):
        paragraph_index += 1
        if _page_break_before(paragraph):
            page += 1
        for node in paragraph.iter():
            name = _local(node.tag)
            if name == "footnoteReference":
                note_id = _attr(node, W, "id")
                if note_id is not None:
                    references[note_id].append({
                        "reference_index": reference_index,
                        "page": page,
                        "paragraph_index": paragraph_index,
                    })
                    reference_index += 1
            elif _has_page_break(node):
                page += 1
    return references


def _read_footnotes(archive: zipfile.ZipFile, references: dict[str, list[dict]], limit: int) -> list[dict]:
    if FOOTNOTES not in archive.namelist():
        return []
    root = ET.fromstring(archive.read(FOOTNOTES))
    notes = []
    for element in root.findall(f".//{_tag('footnote')}"):
        note_id = _attr(element, W, "id")
        if note_id is None or note_id.startswith("-"):
            continue
        paragraphs = [re.sub(r"\s+", " ", _text(item, accepted_only=True)).strip()
                      for item in element.findall(f"./{_tag('p')}")]
        paragraphs = [value for value in paragraphs if value]
        note_references = references.get(note_id, [])
        notes.append({
            "id": note_id,
            "text": "\n\n".join(paragraphs),
            "paragraphs": paragraphs,
            "page": note_references[0]["page"] if note_references else None,
            "references": note_references,
        })
        if len(notes) >= limit:
            break
    return notes


def inspect_docx_package(path: Path, limit: int, max_pages: int = 1_000, max_runs: int | None = None) -> dict:
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) > limit:
            raise ValueError("DOCX archive member count exceeds configured limit.")
        if DOCUMENT not in archive.namelist():
            raise ValueError("DOCX has no word/document.xml part.")
        root = ET.fromstring(archive.read(DOCUMENT))
        pagination = _pagination(root)
        comments = _read_comments(archive)
        footnotes = _read_footnotes(archive, _note_references(root), limit)
        parts = tuple((name, ET.fromstring(archive.read(name)))
                      for name in sorted(archive.namelist()) if PART_PATTERN.fullmatch(name))
        typography, part_typography, typography_coverage = _page_typography(
            root, archive, max_pages, max_runs or limit, parts)
    return {
        "pagination": pagination,
        "revisions": _revision_ledger(root, limit),
        "comments": _comment_threads(comments, _comment_anchors(root), limit),
        "footnotes": footnotes,
        "page_typography": typography,
        "part_typography": part_typography,
        "typography_coverage": typography_coverage,
    }


class _HTMLBlocks(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.depth = 0
        self.current: list[str] = []
        self.blocks: list[str] = []

    def _append(self, value: str) -> None:
        if self.depth or self.current:
            self.current.append(value)

    def handle_starttag(self, tag: str, attrs) -> None:
        if self.depth == 0:
            self.current = []
        self.current.append(self.get_starttag_text())
        self.depth += 1

    def handle_startendtag(self, tag: str, attrs) -> None:
        value = self.get_starttag_text()
        if self.depth:
            self.current.append(value)
        else:
            self.blocks.append(value)

    def handle_endtag(self, tag: str) -> None:
        self._append(f"</{tag}>")
        self.depth = max(0, self.depth - 1)
        if self.depth == 0 and self.current:
            self.blocks.append("".join(self.current))
            self.current = []

    def handle_data(self, data: str) -> None:
        self._append(data)

    def handle_entityref(self, name: str) -> None:
        self._append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._append(f"&#{name};")


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def paginate_mammoth_html(html: str, page_starts: list[int], max_pages: int) -> list[dict]:
    parser = _HTMLBlocks()
    parser.feed(html)
    blocks = parser.blocks or ([html] if html else [])
    blocks = [block for block in blocks if not re.search(r'\bid=["\'](?:footnote|endnote)-\d', block)]
    starts = sorted(set(max(0, min(len(blocks), value)) for value in (page_starts or [0])))
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    pages = []
    for page_index, start in enumerate(starts[:max_pages]):
        end = starts[page_index + 1] if page_index + 1 < len(starts) else len(blocks)
        page_html = "".join(blocks[start:end])
        text_parser = _HTMLText()
        text_parser.feed(page_html)
        pages.append({
            "page": page_index + 1,
            "html": page_html,
            "markdown": mammoth_html_to_markdown(page_html),
            "text": re.sub(r"\s+", " ", " ".join(text_parser.parts)).strip(),
            "html_block_start": start,
            "html_block_end": end,
            "method": "Mammoth top-level HTML blocks mapped to OOXML page-break indexes",
        })
    return pages or [{"page": 1, "html": "", "markdown": "", "text": "", "html_block_start": 0, "html_block_end": 0,
                      "method": "Mammoth top-level HTML blocks mapped to OOXML page-break indexes"}]
