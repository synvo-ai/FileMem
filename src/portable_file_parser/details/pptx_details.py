"""Distinct static typography and declared effects, without text-region mappings."""
from xml.etree import ElementTree as ET

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"


def slide_style_summary(slide, shapes):
    families, sizes = set(), set()
    theme = {}
    bold_counts = {"bold": 0, "regular": 0, "unknown": 0}
    title_bold_counts = {"bold": 0, "regular": 0, "unknown": 0}
    master = slide.slide_layout.slide_master
    for relation in master.part.rels.values():
        if relation.reltype.endswith("/theme") and not relation.is_external:
            root = ET.fromstring(relation.target_part.blob)
            for family, prefix in (("majorFont", "+mj-"), ("minorFont", "+mn-")):
                node = root.find(f".//{A}{family}")
                if node is not None:
                    for tag, suffix in (("latin", "lt"), ("ea", "ea"), ("cs", "cs")):
                        item = node.find(A + tag)
                        if item is not None and item.get("typeface"):
                            theme[prefix + suffix] = item.get("typeface")

    def collect(paragraph, shape):
        level = paragraph.level + 1
        inherited = []
        style_name = "otherStyle"
        if shape.is_placeholder:
            style_name = "titleStyle" if "TITLE" in str(shape.placeholder_format.type) else "bodyStyle"
            for container in (slide.slide_layout, master):
                matches = [s for s in container.placeholders if s.placeholder_format.idx == shape.placeholder_format.idx]
                if matches:
                    inherited.extend(matches[0]._element.findall(f".//{A}lvl{level}pPr/{A}defRPr"))
                    inherited.extend(matches[0]._element.findall(f".//{A}pPr/{A}defRPr"))
        inherited.extend(master.element.findall(f".//{P}{style_name}/{A}lvl{level}pPr/{A}defRPr"))
        defaults = paragraph._p.findall(f"{A}pPr/{A}defRPr")
        defaults += shape._element.findall(f".//{A}lstStyle/{A}lvl{level}pPr/{A}defRPr")
        for run in paragraph.runs:
            if not run.text.strip():
                continue
            cascade = run._r.findall(A + "rPr") + defaults + inherited
            bold_value = next(
                (node.get("b") for node in cascade if node.get("b") is not None),
                None,
            )
            if bold_value is None:
                bold_value = run.font.bold
            if bold_value is True or str(bold_value).casefold() in {"1", "true", "on"}:
                bold_state = "bold"
            elif bold_value is False or str(bold_value).casefold() in {"0", "false", "off"}:
                bold_state = "regular"
            else:
                bold_state = "unknown"
            bold_counts[bold_state] += 1
            if shape.is_placeholder and "TITLE" in str(shape.placeholder_format.type).upper():
                title_bold_counts[bold_state] += 1
            size = next((node.get("sz") for node in cascade if node.get("sz")), None)
            if size is not None:
                sizes.add(float(size) / 100)
            for tag in ("latin", "ea", "cs"):
                name = next((child.get("typeface") for node in cascade if (child := node.find(A + tag)) is not None and child.get("typeface")), None)
                if name:
                    resolved = theme.get(name, name)
                    if not resolved.startswith("+"):
                        families.add(resolved)

    for shape in shapes:
        if getattr(shape, "has_text_frame", False):
            for paragraph in shape.text_frame.paragraphs:
                collect(paragraph, shape)
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                for cell in row.cells:
                    for paragraph in cell.text_frame.paragraphs:
                        collect(paragraph, shape)
    transitions, effects = set(), set()
    for node in slide.element.iter():
        local = node.tag.rsplit("}", 1)[-1]
        if local == "transition":
            transitions.update(child.tag.rsplit("}", 1)[-1] for child in node if child.tag.rsplit("}", 1)[-1] not in {"sndAc", "extLst"})
        if local in {"effectLst", "effectDag"}:
            effects.update(child.tag.rsplit("}", 1)[-1] for child in node)
        if local in {"anim", "animClr", "animEffect", "animMotion", "animRot", "animScale", "cmd", "set"}:
            effects.add(node.get("filter") or local)
        if local == "cTn" and node.get("presetClass"):
            effects.add(node.get("presetClass") + ":" + node.get("presetID", "unknown"))
    return {
        "typography": {"font_families": sorted(families), "font_sizes_pt": sorted(sizes)},
        "bold_counts": bold_counts,
        "title_bold_counts": title_bold_counts,
        "transitions": sorted(transitions),
        "effects": sorted(effects),
    }
