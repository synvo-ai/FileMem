"""Reading the coverage receipts that set operations leave behind."""

import json


def is_complete(receipt):
    return bool(receipt.get("complete", receipt.get("exhaustive", False)))


def is_profile_boundary(receipt):
    """A non-empty candidate set that was filtered for the question's topic."""
    return bool(
        isinstance(receipt, dict)
        and receipt.get("profile_candidate_filter")
        and receipt.get("member_refs")
    )


def is_complete_profile_set(receipt):
    return (
        is_profile_boundary(receipt) and is_complete(receipt)
        and isinstance(receipt.get("set_id"), str)
    )


def member_files(receipt):
    """The (source, path) members of a set."""
    return {
        tuple(ref) for ref in receipt.get("member_refs") or []
        if isinstance(ref, (tuple, list)) and len(ref) == 2
    }


def list_files(files):
    """Render (source, path) pairs for a message to the model."""
    return json.dumps(
        [{"source_id": source_id, "path": path} for source_id, path in files],
        ensure_ascii=False,
    )
