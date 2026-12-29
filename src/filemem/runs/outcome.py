"""Deterministic run-outcome classification for dual-metric reporting.

Separates groundedness/budget abstention (the harness correctly blocked an
answer) from provider/transport failure (the runtime failed) so model quality
and integration failures are not conflated. Application-owned: the replaceable
strategy must not own outcome authority.
"""

HARNESS_ABSTAINED = "harness_abstained"
RUNTIME_FAILURE = "runtime_failure"

# Codes where the harness intentionally withheld output or ran out of a guard.
_HARNESS_CODES = frozenset(
    {
        "invalid_citations",
        "content_lookup_required",
        "task_plan_required",
        "task_review_required",
        "no_progress",
        "budget_exhausted",
        "stale_evidence",
        "stale_set",
        "permission_denied",
    }
)


def classify_failure(code):
    """Map a run error code to a coarse failure class; never raises."""
    return HARNESS_ABSTAINED if code in _HARNESS_CODES else RUNTIME_FAILURE
