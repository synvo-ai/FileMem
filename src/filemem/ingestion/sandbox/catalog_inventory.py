"""Fixed native structural inventory, loaded before the worker is restricted."""
import io
import posixpath


def count_units(data, kind, formats=None, reader=None):
    if kind == "pdf":
        document = reader(io.BytesIO(data), strict=True)
        if document.is_encrypted:
            raise ValueError("encrypted_inventory")
        return len(document.pages)
    if kind not in {"pptx", "xlsx"}:
        raise ValueError("unsupported_inventory")
    spreadsheet = kind == "xlsx"
    base, part = ("xl", "workbook") if spreadsheet else ("ppt", "presentation")
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main" if spreadsheet else "http://schemas.openxmlformats.org/presentationml/2006/main"
    office_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    archive, names = formats._package(data)
    with archive:
        root = formats._xml(archive, f"{base}/{part}.xml")
        if root.tag != f"{{{ns}}}{part}":
            raise ValueError("invalid_inventory_root")
        containers = root.findall(f"{{{ns}}}" + ("sheets" if spreadsheet else "sldIdLst"))
        if len(containers) > 1 or (spreadsheet and not containers):
            raise ValueError("missing_inventory_list")
        relations = formats._xml(archive, f"{base}/_rels/{part}.xml.rels")
        if relations.tag != f"{{{package_rel}}}Relationships":
            raise ValueError("invalid_relationship_root")
        by_id = {}
        for rel in relations:
            rid = rel.get("Id")
            if rel.tag != f"{{{package_rel}}}Relationship" or not rid or rid in by_id:
                raise ValueError("invalid_relationship")
            by_id[rid] = rel
        ids, targets = set(), set()
        unit = "sheet" if spreadsheet else "sldId"
        for child in containers[0] if containers else ():
            rid = child.get(f"{{{office_rel}}}id")
            if child.tag != f"{{{ns}}}{unit}" or rid in ids or rid not in by_id:
                raise ValueError("invalid_inventory_unit")
            ids.add(rid)
            rel = by_id[rid]
            target = rel.get("Target", "")
            types = {f"{office_rel}/worksheet", f"{office_rel}/chartsheet"} if spreadsheet else {f"{office_rel}/slide"}
            if (rel.get("Type") not in types or rel.get("TargetMode", "Internal") != "Internal"
                    or not target or "\\" in target
                    or any(x in target for x in (":", "?", "#", "%"))
                    or any(x in {"..", ".", ""} for x in target.removeprefix("/").split("/"))):
                raise ValueError("unsafe_inventory_relationship")
            resolved = target[1:] if target.startswith("/") else posixpath.join(base, target)
            if not resolved.startswith(base + "/") or resolved not in names or resolved in targets:
                raise ValueError("missing_or_duplicate_inventory_part")
            targets.add(resolved)
        return len(ids)
