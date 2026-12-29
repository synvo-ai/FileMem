"""Tool failures the model can act on, and the advice that goes with each."""

from filemem.agent.perception.policy import MEDIA_INSPECTION_FAILURES

# Any other failure (revoked access, stale evidence, cancellation, an exhausted
# run budget) ends the run instead of becoming a tool result.
RECOVERABLE_ERRORS = frozenset({
    "invalid_tool",
    "invalid_input",
    "content_lookup_required",
    "question_anchor_read_required",
    "filesystem_unavailable",
    "evidence_budget_full",
    "aggregate_search_budget",
    "profile_candidate_set_required",
    "aggregate_set_too_large",
    "set_coverage_required",
    "escalation_disabled",
    "no_progress",
    "task_plan_required",
    "media_discovery_required",
    "media_blocked_by_budget",
    "video_candidate_screen_required",
    "video_candidate_boundary_required",
    "video_candidate_set_incomplete",
    "video_candidate_boundary_too_large",
    "vision_inspection_budget",
    "video_inspection_budget",
    "video_sparse_required",
    "result_storage_full",
    "result_unavailable",
}) | MEDIA_INSPECTION_FAILURES

_STALE_SET = (
    "This set is no longer current and was not used. Do not reuse its set_id "
    "or continue its old offset. If collection is still needed, make a new "
    "analyze_set call with the original task-justified source and filters, "
    "starting at offset 0. Reassess coverage against the new result; otherwise "
    "answer from current evidence with the missing coverage stated. "
    "No collection was automatically retried."
)
_SCREEN_BOUNDARY = (
    "Call screen_video_candidates with 2-64 exact video paths copied from current "
    "inventory or search results; a complete boundary is not required. Unlisted "
    "videos stay unassessed. Alternatively answer from evidence already collected."
)
_MEDIA_FAILURE = (
    "This media operation did not produce a complete usable observation. "
    "Do not repeat the same file and operation unchanged. Preserve and use "
    "evidence already collected; continue with another relevant authorized "
    "candidate or answer with the coverage gap stated. A failed or unsampled "
    "media item is not evidence that the content is absent."
)
_INSTRUCTIONS = {
    "media_blocked_by_budget": (
        "The requested media operation was not started because its measured or "
        "estimated cost does not fit the remaining run time. Do not retry this "
        "or broaden to another media file in this run. Finish from evidence "
        "already collected, and state any unresolved coverage explicitly."
    ),
    "video_inspection_budget": (
        "Do not repeat this same mode with another range or wording. "
        "Dense R3 (one per video) and query-conditioned R4 (up to three per "
        "video, on different segments) have separate budgets; use R4 for a "
        "focused visual attribute, count or exact-text question "
        "after reading the sparse map. Reuse observations or answer with the "
        "coverage collected so far."
    ),
    "video_sparse_required": (
        "Call caption_video_sparse first and read its R2 segment map. Then "
        "select the relevant segment for at most one dense R3 or one "
        "query-conditioned R4 pass; exact attributes/text usually call for R4."
    ),
    "video_candidate_screen_required": (
        "Call screen_video_candidates with the exact source_id and complete paths array "
        "in the error message before calling per-clip video perception. The screen is "
        "navigation only; inspect selected clips with caption_video_sparse before "
        "answering visual claims."
    ),
    "video_candidate_boundary_required": _SCREEN_BOUNDARY,
    "video_candidate_set_incomplete": _SCREEN_BOUNDARY,
    "video_candidate_boundary_too_large": (
        "Use analyze_set to establish a narrower complete R0 boundary justified by the "
        "question, then screen all videos in that boundary. Do not skip screening or "
        "treat a ranked page as complete coverage."
    ),
    "task_plan_required": (
        "Call update_plan before retrying candidate screening. For a comparison, use a "
        "separate obligation for each requested facet, bind the exact candidate set when "
        "available, and record what evidence will decide each facet. Screen descriptions "
        "only help select candidates; they do not support final visual claims."
    ),
    **dict.fromkeys(MEDIA_INSPECTION_FAILURES, _MEDIA_FAILURE),
}
_READ_LOCATED_ROW = (
    "Do not page this non-citable workbook projection. Read the exact selected "
    "source_id/path from the error with a focused question, then cite the "
    "returned source evidence. Continue from that located R1 text."
)


def is_recoverable(exc, tool):
    """Whether the model may see this failure and continue the run."""
    return exc.code in RECOVERABLE_ERRORS or _is_stale_set(exc, tool)


def _is_stale_set(exc, tool):
    return exc.code == "stale_set" and tool == "analyze_set"


def error_payload(exc, tool):
    """Describe a recoverable failure with what the model can usefully do next."""
    error = {"code": exc.code, "message": str(exc)}
    if _is_stale_set(exc, tool):
        error["instruction"] = _STALE_SET
    elif exc.code == "content_lookup_required" and isinstance(exc.details, dict):
        error["instruction"] = _READ_LOCATED_ROW
    elif exc.code in _INSTRUCTIONS:
        error["instruction"] = _INSTRUCTIONS[exc.code]
    if exc.details is not None:
        error["details"] = exc.details
    return error
