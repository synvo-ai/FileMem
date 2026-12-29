"""Read legacy PPTX comments without confusing them with speaker notes."""
import posixpath
import zipfile
from xml.etree import ElementTree as ET


def comments_by_slide(path, limit):
    comments = {}
    warnings = []
    with zipfile.ZipFile(path) as archive:
        def read(name):
            if name not in archive.namelist():
                return None
            if archive.getinfo(name).file_size > 4 * 1024 * 1024:
                warnings.append(f"Oversized PPTX comment part skipped: {name}")
                return None
            return ET.fromstring(archive.read(name))
        authors = {}
        root = read("ppt/commentAuthors.xml")
        if root is not None:
            authors = {item.get("id"): item.get("name") for item in root}
        for name in archive.namelist():
            if not name.startswith("ppt/slides/_rels/") or not name.endswith(".rels"):
                continue
            root = read(name)
            if root is None:
                continue
            slide_part = "ppt/slides/" + name.rsplit("/", 1)[-1].removesuffix(".rels")
            for relation in root:
                kind = relation.get("Type", "").rsplit("/", 1)[-1]
                if kind != "comments" or relation.get("TargetMode") == "External":
                    continue
                target = posixpath.normpath(posixpath.join("ppt/slides", relation.get("Target", "")))
                part = read(target)
                if part is None:
                    continue
                for item in list(part)[:limit]:
                    comments.setdefault(slide_part, []).append({"id": item.get("idx"), "author": authors.get(item.get("authorId")), "date": item.get("dt"), "text": "".join(element.text or "" for element in item.iter() if element.tag.endswith("}text"))})
        if any("threadedComment" in name or name.startswith("ppt/persons/") for name in archive.namelist()):
            warnings.append("Modern PPTX threaded comments are not fully interpreted; legacy comments and speaker notes are preserved.")
    return comments, warnings
