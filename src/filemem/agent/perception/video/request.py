"""One request to look at a video: checked arguments and how to store the result."""

import json
import math
from dataclasses import dataclass

from filemem.agent.perception.query_keys import video_manifest_query_hash
from filemem.agent.perception.video.limits import (
    SPARSE_VIDEO_SEGMENT_SECONDS,
    VIDEO_QUERY_NARROW_SPAN_SECONDS,
    VIDEO_QUERY_WIDE_MAX_FRAMES,
    VIDEO_REFINEMENT_MAX_FRAMES,
)
from filemem.errors import FileMemError

_MODES = {
    "caption_video_sparse": "sparse",
    "caption_video_dense": "dense",
    "caption_video_query": "query",
}
_FIELDS = {
    "sparse": {"source_id", "path"},
    "dense": {"source_id", "path", "start", "end", "count"},
    "query": {"source_id", "path", "question", "start", "end", "count"},
}
_PRODUCERS = {
    "sparse": "builtin.vision.portable_video",
    "dense": "builtin.vision.portable_video.dense",
    "query": "builtin.vision.portable_video.query",
}


@dataclass
class VideoRequest:
    """A sparse map of a whole video, or a closer look at one interval."""

    mode: str
    source_id: str
    path: str
    start: float | None = None
    end: float | None = None
    count: int | None = None
    question: str | None = None
    # How the interval was moved to fit into one segment, if it was.
    adjustment: dict | None = None

    @property
    def producer(self):
        return _PRODUCERS[self.mode]

    @property
    def key(self):
        """Identify the exact interval and question; a sparse map has none."""
        return video_manifest_query_hash(self.mode, {
            "start": self.start, "end": self.end, "count": self.count, "question": self.question})

    @property
    def context(self):
        if self.mode == "sparse":
            return None
        prefix = f"query:{self.question}|" if self.mode == "query" else "video-"
        return f"{prefix}cache-{self.key}"

    @property
    def has_interval(self):
        return self.start is not None and self.end is not None


def parse_video_request(call):
    """Check the arguments of a captioning tool and return the request."""
    try:
        args = json.loads(call.arguments)
    except (TypeError, json.JSONDecodeError) as exc:
        raise FileMemError("Video facade arguments must be valid JSON.", "invalid_tool", 2) from exc
    mode = _MODES[call.name]
    if not isinstance(args, dict) or set(args) - _FIELDS[mode]:
        raise FileMemError("Video facade received an unsupported field.", "invalid_tool", 2)
    if (not isinstance(args.get("source_id"), str) or not args["source_id"].strip()
            or not isinstance(args.get("path"), str) or not args["path"].strip()):
        raise FileMemError("Video facade requires source_id and path.", "invalid_tool", 2)
    request = VideoRequest(mode, **args)
    if mode == "query":
        _check_question(request)
    _check_interval(request)
    if mode == "query":
        _fit_one_segment(request)
    _check_count(request)
    return request


def _check_question(request):
    question = request.question
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        raise FileMemError("Query-conditioned video captioning requires a bounded question.", "invalid_tool", 2)
    if None in (request.start, request.end, request.count):
        raise FileMemError(
            "Query-conditioned video inspection requires start, end, and count. "
            "Read the sparse segment map first, then inspect one segment at a time.",
            "invalid_tool", 2,
        )


def _check_interval(request):
    start, end = request.start, request.end
    for key, value in (("start", start), ("end", end)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value)):
            raise FileMemError(f"Video {key} must be numeric.", "invalid_tool", 2)
    if start is not None and start < 0:
        raise FileMemError("Video start must be non-negative.", "invalid_tool", 2)
    if end is not None and (end <= 0 or (start is not None and end <= start)):
        raise FileMemError("Video end must be greater than start.", "invalid_tool", 2)


def _fit_one_segment(request):
    """Move a short interval that crosses a segment boundary into one segment.

    The segment that holds most of the interval is kept, the earlier one on a
    tie, and the result reports what was inspected. Longer intervals are refused.
    """
    start, end = float(request.start), float(request.end)
    first = math.floor(start / SPARSE_VIDEO_SEGMENT_SECONDS)
    last = math.floor((end - 1e-9) / SPARSE_VIDEO_SEGMENT_SECONDS)
    boundary = (first + 1) * SPARSE_VIDEO_SEGMENT_SECONDS
    if end - start > SPARSE_VIDEO_SEGMENT_SECONDS + 1e-9:
        _refuse_long_interval(start, end, boundary if last == first + 1 else None)
    if first == last:
        return
    if boundary - start >= end - boundary:
        request.start, request.end = start, boundary
    else:
        request.start, request.end = boundary, end
    count = request.count
    if isinstance(count, int) and not isinstance(count, bool) and count >= 1:
        kept = (request.end - request.start) / (end - start)
        request.count = max(1, round(count * kept))
    request.adjustment = {
        "requested": {"start": start, "end": end},
        "inspected": {"start": request.start, "end": request.end},
        "reason": (
            "The requested range crossed the 60-second segment boundary at "
            f"{boundary:g}s; the segment holding most of it was inspected. "
            "Query the remaining part separately only if it is needed."
        ),
    }


def _refuse_long_interval(start, end, boundary):
    details = None
    next_action = "Locate a narrower interval in the sparse segment map."
    if boundary is not None:
        details = {"segment_ranges": [
            {"start": start, "end": boundary}, {"start": boundary, "end": end}]}
        next_action = "Use the returned ranges to inspect relevant segments separately."
    raise FileMemError(
        "A query video range may span at most 60 seconds within the sparse "
        "segment map (a range up to 60 seconds that crosses a boundary is "
        "clamped automatically). Accepted form: start=<s>, end=<s> with "
        "end-start <= 60 (for example start=120, end=180), plus count. "
        + next_action,
        "invalid_tool", 2,
        details=details,
    )


def _check_count(request):
    count, limit, note = request.count, VIDEO_QUERY_WIDE_MAX_FRAMES, "."
    if (request.mode == "query"
            and request.end - request.start <= VIDEO_QUERY_NARROW_SPAN_SECONDS + 1e-9):
        limit = VIDEO_REFINEMENT_MAX_FRAMES
        note = f" (up to {VIDEO_QUERY_WIDE_MAX_FRAMES} for query windows wider than 30 seconds)."
    if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= limit):
        raise FileMemError(f"Video count must be an integer from 1 to {limit}{note}", "invalid_tool", 2)
