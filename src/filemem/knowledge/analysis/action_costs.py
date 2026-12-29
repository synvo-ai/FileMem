"""Pure same-target query-shape timing, separate from provider telemetry.

The application binds the returned request shape to its existing exact run,
source/version/locus, producer, settings and loaded-code key. Only the query's
text is generalized. No source/page/region, model or call-count transfer occurs.
"""

import math

from filemem.knowledge.analysis.escalation import MeasuredCost


PROFILE_VERSION = "same-target-query-shape-v1"
_OPERATIONS = {"inspect_image", "caption_video_query", "read"}


def total_action_sample(row):
    """Only full-action milliseconds may enter the controller's estimator.

    Unlabelled historical in-run rows retain their original action semantics;
    explicitly labelled provider timings and currency values never alias them.
    """
    return (row.get("cost_metric", "action_wall_ms") == "action_wall_ms"
            and row.get("currency") is None)


def _nonnegative(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except (OverflowError, ValueError):
        return False


def _usage_kind(row, detail):
    """Closed typed accounting roles; unknown/historical rows stay conservative.

    Roles are application-authored telemetry, not inferred from absent counters.
    Contradictory operation/role/backend combinations cannot make work free.
    """
    role, operation, backend = (detail.get("accounting_role"),
                                row.get("operation"), row.get("backend"))
    if ((role == "envelope" and operation in ("action", "index"))
            or (role == "local_stage" and operation == "action")):
        return "timing"
    if role != "provider":
        return None
    if (operation in ("answering", "verification") and backend == "answering"
            or operation == "vision" and backend in ("main", "api", "mineru")):
        return "llm"
    if operation == "asr" and backend in ("builtin", "api"):
        return "builtin_asr" if backend == "builtin" else "api_asr"
    return None


def _metric_applies(field, kind):
    if kind is None or field == "duration_ms":
        return True
    if field in ("audio_seconds", "attempted_audio_seconds", "inference_audio_seconds"):
        return kind in ("builtin_asr", "api_asr")
    return kind in ("llm", "api_asr")


def _inference_evidenced(detail):
    """An incomplete invocation or contradictory cache metadata proves no amount."""
    if detail.get("status") == "pending":
        return False
    if detail.get("cache_hit") is True:
        return (detail.get("inference_performed") is False
                and detail.get("inference_audio_seconds") == 0)
    return detail.get("inference_performed") is True


def usage_summary(records, *, ordered=False):
    """Reconcile raw attempts without converting missing usage to free work.

    The latency sum counts work, while interval union counts occupied wall time.
    Neither includes idle gaps; whole-run elapsed time must be measured separately.
    Currency subtotals stay separate and are never inferred from token counts.
    Production callers stream rows ordered by started_at with ordered=True;
    memory is independent of attempt count. Small unordered fixture collections
    use the default sorting path. Out-of-order streams are rejected.
    Explicit envelopes/local stages have timing but no provider consumption.
    Untyped or unrecognized historical rows retain all-metrics applicability;
    missing applicable counters remain unknown. New audio quantities are never
    reconstructed from byte counts or the ambiguous legacy audio_seconds field.
    """
    rows = records if ordered else sorted(records, key=lambda row: (
        row.get("started_at") if _nonnegative(row.get("started_at")) else float("inf")))
    result = {"attempts": 0, "outcomes": {}, "metrics": {}, "currencies": {},
              "unpriced_attempts": 0, "timing_metrics": {}, "metric_applicability": {},
              "currency_applicability": {"applicable_attempts": 0, "not_applicable_attempts": 0}}
    fields = ("prompt_tokens", "cached_prompt_tokens", "completion_tokens",
              "total_tokens", "duration_ms", "audio_seconds",
              "attempted_audio_seconds", "inference_audio_seconds")
    for field in fields:
        result["metrics"][field] = {"known_total": 0, "unknown_attempts": 0, "total": 0}
        result["metric_applicability"][field] = {"applicable_attempts": 0, "not_applicable_attempts": 0}
    occupied, end, previous_start, missing_intervals = 0, None, None, 0
    for row in rows:
        result["attempts"] += 1
        detail = row.get("detail") or {}
        if not isinstance(detail, dict):
            detail = {}
        status = detail.get("status", "unknown")
        kind = _usage_kind(row, detail)
        for field in fields:
            applicability = result["metric_applicability"][field]
            if not _metric_applies(field, kind):
                applicability["not_applicable_attempts"] += 1
                continue
            applicability["applicable_attempts"] += 1
            value = row.get(field, detail.get(field))
            metric = result["metrics"][field]
            if (not _nonnegative(value)
                    or (field.endswith("tokens") and type(value) is not int)
                    or (field == "duration_ms" and status == "pending")
                    or (field == "inference_audio_seconds" and kind in ("builtin_asr", "api_asr")
                        and not _inference_evidenced(detail))):
                metric["unknown_attempts"] += 1
            else:
                metric["known_total"] += value
        result["outcomes"][status] = result["outcomes"].get(status, 0) + 1
        start, duration = row.get("started_at"), row.get("duration_ms")
        if (_nonnegative(start) and _nonnegative(duration) and status != "pending"):
            if previous_start is not None and start < previous_start:
                raise ValueError("Usage intervals must be ordered by started_at")
            previous_start = start
            start, stop = start * 1000, start * 1000 + duration
            occupied += max(0, stop - max(start, end if end is not None else start))
            end = max(stop, end if end is not None else stop)
        else:
            missing_intervals += 1
        metric = detail.get("metric", "unspecified_duration_ms")
        group = result["timing_metrics"].setdefault(metric, {"known_total": 0, "unknown_attempts": 0})
        if _nonnegative(duration) and status != "pending":
            group["known_total"] += duration
        else:
            group["unknown_attempts"] += 1
        currency, amount = detail.get("currency"), detail.get("amount")
        priced = isinstance(currency, str) and bool(currency) and _nonnegative(amount)
        cached_only = (kind in ("llm", "builtin_asr", "api_asr")
                       and detail.get("cache_hit") is True
                       and detail.get("inference_performed") is False and not priced)
        currency_applicable = kind != "timing" and not cached_only
        result["currency_applicability"][
            "applicable_attempts" if currency_applicable else "not_applicable_attempts"] += 1
        if currency_applicable and priced:
            result["currencies"][currency] = result["currencies"].get(currency, 0) + amount
        elif currency_applicable:
            result["unpriced_attempts"] += 1
    for metric in result["metrics"].values():
        metric["total"] = metric["known_total"] if not metric["unknown_attempts"] else None
    result["occupied_wall_ms"] = occupied if not missing_intervals else None
    result["known_occupied_wall_ms"] = occupied
    result["coverage"] = "Recorded attempts only; missing usage and pending durations are unknown."
    return result


def _bucket(value):
    return 0 if value == 0 else 1 << (value - 1).bit_length()


def query_shape_arguments(operation, arguments):
    """Return a content-free query descriptor plus unchanged non-query args.

    Query length is bounded by the existing 2,000-character inspection limit.
    Character count, UTF-8 byte count and line count receive power-of-two upper
    bounds. Arguments have already been parsed by the application; malformed or
    unsupported requests return None. The descriptor is never dispatched.
    """
    if operation not in _OPERATIONS or not isinstance(arguments, dict):
        return None
    question = arguments.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        return None
    try:
        size = len(question.encode("utf-8"))
    except UnicodeError:
        return None
    shaped = dict(arguments)
    shaped["question"] = {"profile": PROFILE_VERSION,
                          "characters_upper": _bucket(len(question)),
                          "utf8_bytes_upper": _bucket(size),
                          "lines_upper": _bucket(question.count("\n") + 1)}
    return shaped


def measured_query_shape_cost(trace, *, key, operation):
    """Successful full-action median for one explicitly matched query shape."""
    if (not isinstance(key, str) or not key or operation not in _OPERATIONS
            or not isinstance(trace, list)):
        return None
    values = []
    for row in trace:
        if (not isinstance(row, dict) or row.get("cost_profile_key") != key
                or row.get("tool") != operation or row.get("outcome") != "ok"
                or row.get("success") is not True or not total_action_sample(row)):
            continue
        value = row.get("wall_ms")
        try:
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                values.append(value)
        except OverflowError:
            continue
    if not values:
        return None
    values.sort()
    middle = len(values) // 2
    median = (values[middle] if len(values) % 2 else
              values[middle - 1] / 2 + values[middle] / 2)
    if median == 0:
        return 0.0  # measured zero stays distinct from unknown (None)
    return MeasuredCost(median, "action_wall_ms",
                        PROFILE_VERSION + ":" + key, len(values))
