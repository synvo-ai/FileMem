"""Which publication-gate failures are guidance rather than blocking errors."""

from filemem.claims.citations import CITATION_MISSING_REQUIRED, CITATION_UNKNOWN_LABEL

# Completeness/precision heuristics that are guidance under advisory gates.
# Access, state, budget and label-identity errors are never in this set.
SOFT_GATE_CODES = frozenset({
    "content_lookup_required",
    "set_member_read_required",
    "profile_candidate_set_required",
    "profile_partial_scope_required",
    "set_coverage_required",
    "fidelity_escalation_required",
    "synthesis_required",
    "task_plan_required",
    "cited_temporal_claim_required",
    "calendar_timezone_claim_required",
    "metadata_content_conflict",
})


def soft_gate_error(exc):
    if exc.code in SOFT_GATE_CODES:
        return True
    if exc.code != "invalid_citations":
        return False
    details = exc.details if isinstance(exc.details, dict) else {}
    # Unknown or missing labels are identity failures and stay blocking;
    # other citation-precision checks (currency literals, metadata-only
    # citations, set answers without content citations) are advisory.
    return details.get("reason") not in {
        CITATION_UNKNOWN_LABEL, CITATION_MISSING_REQUIRED,
    } and "too long" not in str(exc)
