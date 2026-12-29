"""Stable keys that bind a stored observation to the request that produced it."""

import hashlib
import json


def normalized_query_hash(value):
    """Stable lineage key for query-conditioned observations."""
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split()).casefold()
    return hashlib.sha256(normalized.encode()).hexdigest() if normalized else None


def video_manifest_query_hash(mode, args):
    """Key a video receipt by the exact requested interval and sampling plan."""
    if mode == "sparse":
        return None
    request = {
        "mode": mode,
        "start": float(args.get("start", 0) or 0),
        "end": (None if args.get("end") is None else float(args["end"])),
        "count": args.get("count"),
    }
    if mode == "query":
        request["question"] = normalized_query_hash(args.get("question"))
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def pdf_visual_manifest_query_hash(question, page):
    """Key a focused PDF visual receipt by normalized query and page."""
    request = {"page": page, "question": normalized_query_hash(question)}
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()
