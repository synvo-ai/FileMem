"""Pure, explainable ranking of observation actions for unmet claims.

This module has no I/O or authority. Inputs come from application-owned live
evidence, producer, calibration and budget adapters. A decision grants no access,
does not execute an action, and does not certify any claim. Dispatch must recheck
all live permissions, lineage, versions and budgets.

Normalized relevance is a relative score, not a calibrated probability. A
representation-entailment estimate may be used in an explicitly selected proxy
mode; it never becomes an estimate that the action will resolve a claim. Unknown
probability/cost inputs remain unknown: no handwritten confidence or cost is
substituted. Any exploration fallback belongs to a separately labelled policy.
"""

from dataclasses import dataclass
import math


POLICY_VERSION = "unmet-observation-ranking-v1"
ACTION_SUCCESS = "action_resolves_claim"
REPRESENTATION_RELIABILITY = "representation_entailment"
SOURCE_RELIABILITY = "source_all_sampled_claims_entailed"
_ESTIMANDS = {ACTION_SUCCESS, REPRESENTATION_RELIABILITY, SOURCE_RELIABILITY}


def _number(value, name, *, minimum=0.0, maximum=None, positive=False):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if (not finite
            or value < minimum or (positive and value <= 0)
            or (maximum is not None and value > maximum)):
        raise ValueError(f"{name} must be finite and within its declared bounds")


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


def normalize_relevance(scores, *, lower_is_better=False):
    """Min-max normalize a finite score batch without changing its order.

    Equal scores (including a singleton) receive 1.0: there is no relative
    preference within this already-discovered batch. This says nothing about
    absolute relevance. Empty input returns an empty tuple. Scaling before
    subtraction avoids overflow for opposite-sign finite extreme values.
    """
    if type(lower_is_better) is not bool:
        raise ValueError("score direction must be a boolean")
    values = tuple(scores)
    for value in values:
        _number(value, "raw relevance", minimum=-float("inf"))
    if not values:
        return ()
    low, high = min(values), max(values)
    if low == high:
        return (1.0,) * len(values)
    span = high - low
    if math.isfinite(span):
        result = tuple((value - low) / span for value in values)
    else:
        scale = max(abs(low), abs(high))
        low_scaled, high_scaled = low / scale, high / scale
        span = high_scaled - low_scaled
        result = tuple((value / scale - low_scaled) / span for value in values)
    return tuple(1.0 - value for value in result) if lower_is_better else result


def normalize_bm25(scores):
    """Normalize SQLite BM25's lower-is-better scores (usually negative)."""
    return normalize_relevance(scores, lower_is_better=True)


@dataclass(frozen=True)
class UnmetClaim:
    claim_id: str
    claim_type: str
    weight: float = 1.0
    unmet: bool = True

    def __post_init__(self):
        _text(self.claim_id, "claim id")
        _text(self.claim_type, "claim type")
        _number(self.weight, "claim weight")
        if type(self.unmet) is not bool:
            raise ValueError("unmet must be a boolean")


@dataclass(frozen=True, order=True)
class ActionIdentity:
    source_id: str
    source_version: str
    path: str
    locus: str
    operation: str
    representation_id: str
    producer_identity: str
    query_hash: str = ""
    scope: str = "source"

    def __post_init__(self):
        if not isinstance(self.scope, str) or self.scope not in {"source", "workspace", "set"}:
            raise ValueError("unknown observation action scope")
        if self.scope == "workspace":
            if self.source_id != "" or self.path != "" or self.operation != "search":
                raise ValueError("workspace discovery must not invent a source or path")
        elif self.scope == "set":
            if not isinstance(self.source_id, str) or self.operation != "analyze_set":
                raise ValueError("set action requires its explicit boundary")
            _text(self.path, "set handle")
        else:
            _text(self.source_id, "source_id")
            _text(self.path, "path")
        for name in ("source_version", "locus", "operation",
                     "representation_id", "producer_identity"):
            _text(getattr(self, name), name)
        if not isinstance(self.query_hash, str):
            raise ValueError("query hash must be text")


@dataclass(frozen=True)
class EmpiricalProbability:
    value: float
    estimand: str
    source: str
    sample_count: int
    interval: tuple[float, float] | None = None

    def __post_init__(self):
        _number(self.value, "probability", maximum=1.0)
        if not isinstance(self.estimand, str) or self.estimand not in _ESTIMANDS:
            raise ValueError("unsupported probability estimand")
        _text(self.source, "probability source identity")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ValueError("probability requires empirical samples")
        if self.interval is not None:
            if type(self.interval) is not tuple or len(self.interval) != 2:
                raise ValueError("probability interval must be a two-value tuple")
            low, high = self.interval
            _number(low, "probability interval", maximum=1.0)
            _number(high, "probability interval", maximum=1.0)
            if not low <= self.value <= high:
                raise ValueError("probability must lie within its interval")


@dataclass(frozen=True)
class MeasuredCost:
    total: float
    metric: str
    source: str
    sample_count: int

    def __post_init__(self):
        _number(self.total, "total measured cost", positive=True)
        _text(self.metric, "cost metric")
        _text(self.source, "cost source identity")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ValueError("cost requires measured samples")


@dataclass(frozen=True)
class ClaimOpportunity:
    claim_id: str
    relevance: float
    probability: EmpiricalProbability | None

    def __post_init__(self):
        _text(self.claim_id, "claim id")
        _number(self.relevance, "normalized relevance", maximum=1.0)
        if self.probability is not None and not isinstance(self.probability, EmpiricalProbability):
            raise ValueError("probability must be empirical or unknown")


@dataclass(frozen=True)
class ObservationAction:
    identity: ActionIdentity
    opportunities: tuple[ClaimOpportunity, ...]
    cost: MeasuredCost | None

    def __post_init__(self):
        if not isinstance(self.identity, ActionIdentity):
            raise ValueError("action requires a canonical identity")
        if type(self.opportunities) is not tuple or not all(
                isinstance(item, ClaimOpportunity) for item in self.opportunities):
            raise ValueError("opportunities must be an immutable typed tuple")
        if self.cost is not None and not isinstance(self.cost, MeasuredCost):
            raise ValueError("cost must be measured or unknown")


@dataclass(frozen=True)
class GainTerm:
    claim_id: str
    weight: float
    relevance: float
    probability: EmpiricalProbability
    gain: float


@dataclass(frozen=True)
class ActionAssessment:
    action: ObservationAction
    status: str
    reasons: tuple[str, ...]
    terms: tuple[GainTerm, ...]
    gain: float | None
    score: float | None


@dataclass(frozen=True)
class EscalationDecision:
    selected: ObservationAction | None
    assessments: tuple[ActionAssessment, ...]
    cost_metric: str
    remaining_budget: float
    probability_estimand: str
    score_basis: str
    policy_version: str = POLICY_VERSION

    def receipt(self):
        """Return a bounded-by-input calculation receipt, never source content."""
        from dataclasses import asdict

        return asdict(self)


def _canonical_actions(actions):
    groups = {}
    for action in actions:
        if not isinstance(action, ObservationAction):
            raise ValueError("actions must be typed observations")
        cost, opportunities = groups.setdefault(action.identity, (action.cost, {}))
        if cost != action.cost:
            raise ValueError("duplicate action has conflicting measured costs")
        for item in action.opportunities:
            previous = opportunities.setdefault(item.claim_id, item)
            if previous != item:
                raise ValueError("duplicate claim/action has conflicting estimates")
    return tuple(
        ObservationAction(identity, tuple(opportunities[key] for key in sorted(opportunities)), cost)
        for identity, (cost, opportunities) in sorted(groups.items())
    )


def rank_escalations(claims, actions, *, remaining_budget, cost_metric,
                     probability_estimand=ACTION_SUCCESS):
    """Choose one budget-fitting action by weighted unmet gain per measured cost.

    A proxy mode is explicit and uniform for the complete comparison: mixing
    action-success probabilities with representation reliability is refused.
    Missing positive-gain inputs exclude the action rather than treating an
    unknown value as zero or one. Assessments retain every canonical candidate,
    including rejected ones; callers still own influential-input lineage.
    """
    _number(remaining_budget, "remaining budget")
    _text(cost_metric, "cost metric")
    if not isinstance(probability_estimand, str) or probability_estimand not in _ESTIMANDS:
        raise ValueError("unsupported probability estimand")
    claim_map = {}
    for claim in claims:
        if not isinstance(claim, UnmetClaim) or claim.claim_id in claim_map:
            raise ValueError("claims must have unique typed identities")
        claim_map[claim.claim_id] = claim
    assessments = []
    for action in _canonical_actions(actions):
        reasons, terms = [], []
        for opportunity in action.opportunities:
            claim = claim_map.get(opportunity.claim_id)
            if claim is None:
                raise ValueError("action references an unknown claim")
            if not claim.unmet or claim.weight == 0 or opportunity.relevance == 0:
                continue
            probability = opportunity.probability
            if probability is None:
                reasons.append(f"probability_unavailable:{claim.claim_id}")
                continue
            if probability.estimand != probability_estimand:
                reasons.append(f"probability_estimand_mismatch:{claim.claim_id}")
                continue
            gain = claim.weight * opportunity.relevance * probability.value
            _number(gain, "weighted claim gain")
            terms.append(GainTerm(claim.claim_id, claim.weight,
                                  opportunity.relevance, probability, gain))
        if action.cost is None:
            reasons.append("cost_unavailable")
        elif action.cost.metric != cost_metric:
            reasons.append("cost_metric_mismatch")
        elif action.cost.total > remaining_budget:
            reasons.append("budget_insufficient")
        gain = None
        if not any(reason.startswith("probability_") for reason in reasons):
            try:
                gain = math.fsum(term.gain for term in terms)
            except OverflowError as exc:
                raise ValueError("total claim gain must be finite") from exc
            _number(gain, "total claim gain")
            if gain == 0:
                reasons.append("no_positive_unmet_gain")
        score = None
        if not reasons:
            score = gain / action.cost.total
            _number(score, "gain per measured cost")
        assessments.append(ActionAssessment(
            action, "eligible" if not reasons else "excluded",
            tuple(reasons), tuple(terms), gain, score,
        ))
    eligible = sorted(
        (item for item in assessments if item.status == "eligible"),
        key=lambda item: (-item.score, item.action.identity),
    )
    return EscalationDecision(
        eligible[0].action if eligible else None,
        tuple(assessments), cost_metric, remaining_budget, probability_estimand,
        ("weighted_action_success_per_measured_cost"
         if probability_estimand == ACTION_SUCCESS
         else "weighted_source_all_sampled_claims_entailed_proxy_per_measured_cost"
         if probability_estimand == SOURCE_RELIABILITY
         else "weighted_representation_reliability_proxy_per_measured_cost"),
    )
