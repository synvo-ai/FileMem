"""Collect bounded task demands without granting support or selecting actions.

Draft representation failures, referenced verifier gaps and authoritative pending
plan IDs are separate inputs. A model's proposed ``status`` cannot clear a pending
obligation. This module performs no retrieval, certification, permission check,
probability estimation or I/O. The application must resolve every retained ID and
label against current canonical evidence before using a demand.
"""

from dataclasses import dataclass, replace
import unicodedata

from filemem.claims.types import CLAIM_TYPES
from filemem.claims.types import importance
from filemem.knowledge.policy.contracts import Evidence


MAX_DRAFTS = 12
MAX_OBLIGATIONS = 12
MAX_CLAIM_TEXT = 1000
MAX_OBLIGATION_TEXT = 200

# Closed machine reasons only. Free-text plan gaps never become instructions or
# routing rules; their presence is represented by the existing known_gaps code.
_REASON_CATEGORIES = {
    **dict.fromkeys((
        "representation_mismatch", "representation_or_quote_not_certified",
        "support_not_certified", "type_not_verified", "set_field_not_certified",
        "set_operand_not_certified", "set_filter_not_certified",
    ), "representation"),
    **dict.fromkeys((
        "missing_support", "support_not_verified", "unsupported_numeric_literal",
        "unsupported_quoted_literal", "unsupported_date_literal", "missing_quote",
        "quote_not_found", "verbatim_not_in_support", "task_claim_not_verified",
        "set_claim_not_verified", "support_not_cited", "compute_operand_not_cited",
        "known_gaps", "counterevidence", "set_support_unavailable",
        "set_field_ambiguous", "set_operand_mismatch", "set_operand_not_selected",
        "set_computation_mismatch", "set_citation_not_operand", "set_filter_mismatch",
    ), "support"),
    **dict.fromkeys((
        "set_referent_not_verified", "referent_not_verified", "scope_not_verified",
        "set_scope_not_verified", "support_outside_set_members", "referent_mismatch",
        "scope_mismatch",
    ), "referent_scope"),
    **dict.fromkeys((
        "missing_set_receipt", "unknown_set_receipt", "set_receipt_incomplete",
        "set_coverage_unverified", "stale_set_generation",
        "set_boundary_lineage_unavailable", "set_boundary_incomplete",
        "set_boundary_unresolved", "set_boundary_changed", "set_boundary_member_mismatch",
        "set_member_coverage_incomplete", "set_operand_lineage_unavailable",
        "incomplete_task_coverage", "coverage_incomplete",
    ), "coverage"),
}


def _identifier(value, name, maximum=512):
    if (not isinstance(value, str) or not value or len(value) > maximum
            or "\x00" in value or any(character.isspace() for character in value)):
        raise ValueError(f"{name} must be a bounded non-empty identifier")
    return value


def _text(value, maximum):
    if (not isinstance(value, str) or not value.strip()
            or len(value) > maximum or "\x00" in value):
        raise ValueError("demand text must be non-empty and within its input bound")
    return " ".join(unicodedata.normalize("NFC", value).split())


def _sequence(value, name, maximum=None):
    if not isinstance(value, (list, tuple)) or (maximum is not None and len(value) > maximum):
        raise ValueError(f"{name} must be a bounded list or tuple")
    return value


def _set_id(value):
    return None if value is None else _identifier(value, "set id", 128)


def _labels(values):
    values = _sequence(values, "support labels")
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("support labels must be positive exact integers")
    return tuple(sorted(set(values)))


def _reason_codes(values):
    result = set()
    for reason in _sequence(values, "reason codes"):
        if isinstance(reason, str) and reason in _REASON_CATEGORIES:
            result.update((reason, _REASON_CATEGORIES[reason]))
    return result


@dataclass(frozen=True)
class Demand:
    id: str
    text: str
    claim_type: str
    evidence_ids: tuple[str, ...]
    support_labels: tuple[int, ...]
    reasons: tuple[str, ...]
    obligation_ids: tuple[str, ...] = ()
    set_id: str | None = None
    weight: float = 1.0

    def __post_init__(self):
        _identifier(self.id, "demand id")
        if _text(self.text, MAX_CLAIM_TEXT) != self.text:
            raise ValueError("demand text must already be canonically normalized")
        if not isinstance(self.claim_type, str) or self.claim_type not in CLAIM_TYPES or self.claim_type == "WORLD":
            raise ValueError("demand requires a known corpus claim type")
        for name in ("evidence_ids", "support_labels", "reasons", "obligation_ids"):
            values = getattr(self, name)
            if type(values) is not tuple:
                raise ValueError("demand collections must be immutable tuples")
            if name == "support_labels":
                _labels(values)
            else:
                for value in values:
                    _identifier(value, name)
            if len(set(values)) != len(values):
                raise ValueError("demand collections must contain unique values")
        if not self.reasons:
            raise ValueError("a demand needs an unresolved reason")
        _set_id(self.set_id)
        importance(self.weight)


def collect_demands(claims, obligations, pending_ids, gaps):
    """Return at most twelve draft plus twelve plan demands, then exact-dedupe.

    Unknown pending IDs and unknown/out-of-range gap references are ignored;
    neither creates a foreign task. Malformed canonical rows and input-bound
    violations raise ValueError instead of silently dropping required work.
    Dedupe uses only NFC/whitespace-normalized text, exact type and exact set ID.
    Draft IDs take precedence over matching plan IDs; all merged obligation IDs
    remain explicit. No paraphrase, scope inference or semantic merge occurs.
    """
    claims = _sequence(claims, "draft claims", MAX_DRAFTS)
    obligations = _sequence(obligations, "canonical obligations", MAX_OBLIGATIONS)
    gaps = _sequence(gaps, "verifier gaps")
    if not isinstance(pending_ids, (list, tuple, set, frozenset)):
        raise ValueError("pending ids must be an explicit collection")
    if any(not isinstance(value, str) for value in pending_ids):
        raise ValueError("pending ids must be text")

    referenced = {}
    global_coverage = set()
    for gap in gaps:
        if not isinstance(gap, dict):
            raise ValueError("verifier gaps must be mappings")
        reason = gap.get("reason")
        codes = _reason_codes([reason])
        index = gap.get("claim_index")
        if type(index) is int and 0 <= index < MAX_DRAFTS and codes:
            referenced.setdefault(index, set()).update(codes)
        elif "claim_index" not in gap and reason == "incomplete_task_coverage":
            global_coverage.update(codes)

    demands, seen_indexes = [], set()
    for claim in claims:
        if not isinstance(claim, dict):
            raise ValueError("draft claims must be mappings")
        index = claim.get("index")
        if type(index) is not int or not 0 <= index < MAX_DRAFTS or index in seen_indexes:
            raise ValueError("draft claim indexes must be unique canonical indexes")
        seen_indexes.add(index)
        kind = claim.get("claim_type")
        if not isinstance(kind, str) or kind not in CLAIM_TYPES:
            raise ValueError("draft claim has an unknown claim type")
        if kind == "WORLD" or claim.get("qualification") == "indicative":
            continue
        assessment = claim.get("assessment", {})
        if not isinstance(assessment, dict):
            raise ValueError("claim assessment must be a mapping")
        reasons = set(referenced.get(index, ()))
        if assessment.get("status") == "unmet":
            reasons.add("assessment_unmet")
            reasons.update(_reason_codes(assessment.get("reasons", [])))
        if not reasons:
            continue
        evidence_ids = []
        for item in _sequence(claim.get("items", []), "canonical evidence"):
            if not isinstance(item, Evidence):
                raise ValueError("claim items must be canonical domain evidence")
            evidence_ids.append(_identifier(item.id, "evidence id"))
        labels = []
        for ref in _sequence(claim.get("evidence", []), "claim references"):
            if not isinstance(ref, dict) or "label" not in ref:
                raise ValueError("claim references need canonical labels")
            labels.extend(_labels([ref["label"]]))
        demands.append(Demand(
            f"claim:{index}", _text(claim.get("text"), MAX_CLAIM_TEXT), kind,
            tuple(sorted(set(evidence_ids))), tuple(sorted(set(labels))),
            tuple(sorted(reasons)), set_id=_set_id(claim.get("set_id")),
        ))

    canonical, pending = {}, set(pending_ids)
    for obligation in obligations:
        if not isinstance(obligation, dict):
            raise ValueError("canonical obligations must be mappings")
        identifier = _identifier(obligation.get("id"), "obligation id", 128)
        if identifier in canonical:
            raise ValueError("canonical obligation ids must be unique")
        canonical[identifier] = obligation
    for identifier in sorted(pending & canonical.keys()):
        obligation = canonical[identifier]
        kind = obligation.get("claim_type")
        if kind is None:  # Untyped proposals are not inferred into typed tasks.
            continue
        if not isinstance(kind, str) or kind not in CLAIM_TYPES:
            raise ValueError("canonical obligation has an unknown claim type")
        if kind == "WORLD":
            continue
        reasons = {"pending_obligation", *global_coverage}
        reasons.update(_reason_codes(obligation.get("support_check", [])))
        certification = obligation.get("certification", {})
        if not isinstance(certification, dict):
            raise ValueError("obligation certification must be a mapping")
        reasons.update(_reason_codes(certification.get("reasons", [])))
        if _sequence(obligation.get("gaps", []), "plan gaps"):
            reasons.update(("known_gaps", "support"))
        demands.append(Demand(
            f"obligation:{identifier}", _text(obligation.get("claim"), MAX_OBLIGATION_TEXT),
            kind, (), _labels(obligation.get("support_labels", [])), tuple(sorted(reasons)),
            (identifier,), _set_id(obligation.get("set_id")),
            importance(obligation.get("weight", 1.0)),
        ))

    merged = {}
    # Input row order cannot change the representative ID of an exact match.
    for demand in sorted(demands, key=lambda item: (
            not item.id.startswith("claim:"),
            int(item.id.split(":", 1)[1]) if item.id.startswith("claim:") else item.id)):
        key = (demand.text, demand.claim_type, demand.set_id)
        previous = merged.get(key)
        if previous is None:
            merged[key] = demand
        else:
            merged[key] = replace(previous, weight=max(previous.weight, demand.weight), **{
                field: tuple(sorted(set(getattr(previous, field)) | set(getattr(demand, field))))
                for field in ("evidence_ids", "support_labels", "reasons", "obligation_ids")
            })
    return tuple(merged.values())


def question_navigation(requirements):
    """Canonical question work as LOCATE navigation, never a submitted assertion.

    Bound entire requirements only; oversized text stays an explicit unresolved
    gap rather than issuing a query truncated across a constraint.
    """
    result = []
    for row in requirements[:MAX_OBLIGATIONS]:
        if (not isinstance(row["text"], str) or len(row["text"]) > MAX_CLAIM_TEXT
                or "\x00" in row["text"]):
            continue
        result.append(Demand("question:" + _identifier(row["id"], "requirement id", 128),
            _text(row["text"], MAX_CLAIM_TEXT), "LOCATE", (), (),
            ("question_acquisition",), weight=2.0))
    return tuple(result)
