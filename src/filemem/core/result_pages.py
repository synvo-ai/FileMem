"""Deterministic bounded views of stored results; authorization stays in services."""

import hashlib
import json
import re

from filemem.errors import FileMemError

DEFAULT_PAGE_CHARS = 4000
MAX_PAGE_CHARS = 12000


def neutral_payload(value):
    """Answer-local labels are supplied separately, never frozen into a cursor."""
    if isinstance(value, dict):
        return {
            key: neutral_payload(child)
            for key, child in value.items()
            if not (key == "citation" and "evidence_id" in value)
        }
    if isinstance(value, list):
        return [neutral_payload(child) for child in value]
    return value


def serialize(payload):
    return json.dumps(neutral_payload(payload), ensure_ascii=False, sort_keys=True)


def page(payload, scope, ref, cursor=None, limit=DEFAULT_PAGE_CHARS):
    if type(limit) is not int or not 256 <= limit <= MAX_PAGE_CHARS:
        raise FileMemError(
            "Result page limit must be 256–12000 characters.", "invalid_tool", 2
        )
    text = serialize(payload)
    identity = hashlib.sha256(
        json.dumps([scope, ref, text], ensure_ascii=False).encode()
    ).hexdigest()
    offset = 0
    notice = None
    if cursor is not None:
        match = (
            re.fullmatch(r"p1\.([a-f0-9]{64})\.([0-9]{1,7})", cursor)
            if isinstance(cursor, str)
            else None
        )
        if not match or match[1] != identity or not 0 < int(match[2]) < len(text):
            # A cursor from another ref, an invented hash or a zero offset
            # cannot be resumed. Restarting this result at its first page is
            # deterministic and costs no model turn; the notice explains it.
            cursor = None
            notice = (
                "The cursor did not belong to this result, so the first page is shown. "
                "Use next_cursor from this result to continue."
            )
        else:
            offset = int(match[2])
    if cursor is None and len(text) <= limit:
        return None  # Preserve small structured results and their current labels.
    end = min(offset + limit, len(text))
    return {
        **({"cursor_notice": notice} if notice else {}),
        "result_ref": ref,
        "format": "json-fragment",
        "content": text[offset:end],
        "offset": offset,
        "total_chars": len(text),
        "has_more": end < len(text),
        "next_cursor": f"p1.{identity}.{end}" if end < len(text) else None,
    }
