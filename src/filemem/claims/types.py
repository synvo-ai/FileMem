"""Closed, shared claim typology used by evidence and task-plan contracts."""

import math

CLAIM_TYPES = (
    "EXIST",
    "LOCATE",
    "META",
    "TEXT-VERBATIM",
    "NUMERIC-TABLE",
    "VISUAL-ATTR",
    "VISUAL-COMPARE",
    "SPEECH",
    "ACOUSTIC",
    "EVENT",
    "REFERENT",
    "AGGREGATE",
    "WORLD",
)


SCOPE_FIELDS = ("subject", "period", "object", "coverage")
COVERAGE = ("record", "selected", "exhaustive", "unknown")


def scope_fields(value=None):
    """Bounded proposed constraints, never an observation or coverage receipt."""
    result = dict.fromkeys(SCOPE_FIELDS)
    result["coverage"] = "unknown"
    if value is None:
        return result
    if not isinstance(value, dict) or set(value) - set(SCOPE_FIELDS):
        raise ValueError("evidence_scope needs only subject, period, object and coverage")
    for key, text in value.items():
        if key == "coverage":
            if not isinstance(text, str) or text not in COVERAGE:
                raise ValueError("scope coverage must be record, selected, exhaustive or unknown")
        elif text is not None and (not isinstance(text, str) or not text.strip()
                or len(text) > 200 or any(ord(c) < 32 for c in text)):
            raise ValueError("scope constraints must be null or bounded non-empty text")
        result[key] = text
    return result


def importance(value=1.0):
    """Scheduling importance is bounded and cannot suppress a required task."""
    if (type(value) not in (int, float) or not 0 < value <= 3
            or not math.isfinite(value)):
        raise ValueError("weight must be finite and greater than zero, at most 3")
    return float(value)
