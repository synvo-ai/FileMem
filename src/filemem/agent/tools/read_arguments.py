"""Shape checks for the arguments of the compact ``read`` tool."""

import re
from pathlib import Path

from filemem.agent.perception.documents.limits import MAX_JOINT_PDF_PAGES
from filemem.errors import FileMemError
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES

_MEDIA_SUFFIXES = IMAGE_SUFFIXES | AUDIO_SUFFIXES | VIDEO_SUFFIXES
_READ_FIELDS = {
    "source_id", "path", "paths", "start_line", "limit", "question", "representation",
    "page", "pages", "count_target",
}
_PDF_SELECTOR_FIELDS = {"representation", "page", "pages", "count_target"}


def _int_between(value, low, high):
    return type(value) is int and low <= value <= high


def check_result_reference(args):
    """Reject a malformed request to reopen a stored result."""
    valid = (
        not set(args) - {"result_ref", "cursor", "result_limit"}
        and isinstance(args.get("result_ref"), str)
        and re.fullmatch(r"r\d{4}", args["result_ref"])
        and ("cursor" not in args or (
            isinstance(args["cursor"], str) and 0 < len(args["cursor"]) <= 128
        ))
        and ("result_limit" not in args or _int_between(args["result_limit"], 256, 12000))
    )
    if not valid:
        raise FileMemError(
            "read result mode requires result_ref and optional bounded cursor/result_limit.",
            "invalid_tool", 2,
        )


def _valid_batch(args):
    paths = args.get("paths")
    return (
        "path" not in args
        and isinstance(paths, list)
        and 2 <= len(paths) <= 12
        and all(isinstance(path, str) and path and len(path) <= 1000 for path in paths)
        and not any(Path(path).suffix.casefold() in _MEDIA_SUFFIXES for path in paths)
        and len(set(paths)) == len(paths)
        and _int_between(args.get("limit", 1), 1, 2)
    )


def _valid_document_selection(args):
    if not isinstance(args, dict) or set(args) - _READ_FIELDS:
        return False
    if not isinstance(args.get("source_id"), str) or not args["source_id"]:
        return False
    if "paths" in args:
        if not _valid_batch(args):
            return False
    elif not isinstance(args.get("path"), str) or not args["path"]:
        return False
    if "start_line" in args and not _int_between(args["start_line"], 1, 1000000):
        return False
    if "limit" in args and (type(args["limit"]) is not int or args["limit"] < 1):
        return False
    question = args.get("question", "")
    return isinstance(question, str) and len(question) <= 2000


def check_document_selection(args):
    """Reject a ``read`` that does not name one document or a bounded batch."""
    if not _valid_document_selection(args):
        raise FileMemError(
            "read requires source_id and path or 2–12 unique paths: provide exact source-relative paths; "
            "copy both from a search/find result. Optional start_line must be an integer "
            "from 1 to 1000000, single-read limit a positive integer, batch limit 1–2, "
            "and question at most 2000 characters. "
            "For a compacted result, call read with result_ref instead of document fields.",
            "invalid_tool",
            2,
        )


def _valid_page_list(args):
    pages = args.get("pages")
    return (
        "limit" not in args
        and isinstance(pages, list)
        and 2 <= len(pages) <= MAX_JOINT_PDF_PAGES
        and all(_int_between(page, 1, 10000) for page in pages)
        and len(set(pages)) == len(pages)
    )


def _valid_pdf_selectors(args):
    representation = args.get("representation")
    selectors = {"page", "pages", "start_line"} & args.keys()
    if representation not in ("text", "visual") or "paths" in args:
        return False
    if Path(str(args.get("path", ""))).suffix.lower() != ".pdf":
        return False
    if representation == "text" and selectors & {"page", "pages"}:
        return False
    if representation == "visual" and (
            not str(args.get("question", "")).strip() or len(selectors) != 1):
        return False
    if "pages" in args and not _valid_page_list(args):
        return False
    if "page" in args and not _int_between(args["page"], 1, 10000):
        return False
    if "count_target" in args:
        target = args["count_target"]
        return (
            representation == "visual" and bool(selectors & {"page", "pages"})
            and isinstance(target, str) and 1 <= len(target.strip()) <= 200
        )
    return True


def check_pdf_selectors(args):
    """Reject page selectors that do not describe one visual or text PDF read."""
    if _PDF_SELECTOR_FIELDS & args.keys() and not _valid_pdf_selectors(args):
        raise FileMemError(
            "PDF representation must be text or visual. Visual reads require a focused question "
            "and one selector: page, 2–8 distinct pages, or start_line. Explicit pages do not use "
            "limit. count_target (1–200 characters) requires representation=visual with page or "
            "pages. Batch document reads and result-ref reads cannot use these selectors.",
            "invalid_tool", 2)


def check_direct_read(args, is_image):
    """Check a read that an application handler serves without translation."""
    if is_image and "start_line" in args:
        raise FileMemError(
            "start_line applies only to extracted document reads.", "invalid_tool", 2,
        )
    question = args.get("question")
    if not args["source_id"] or not args["path"] or (
            "question" in args and (not question.strip() or len(question) > 2000)):
        raise FileMemError(
            "read requires source_id and path; question/start_line are optional and bounded.",
            "invalid_tool", 2,
        )
