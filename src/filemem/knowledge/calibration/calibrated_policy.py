"""Calibrated-cell registry interface and pure one-action selection.

This module fixes the interface an empirical registry must satisfy and the
controller semantics that consume it, with no I/O or authority:

* ``CellCertificate`` wraps one exact-cell ``assess_cell`` output and
  refuses any output that is internally inconsistent. ``CellRegistry`` looks a
  cell up only by its complete 13-field identity; there is no nearest-cell,
  alias or handwritten fallback.
* Reliability inputs stay distinct: ``unknown_cell`` (no exact cell),
  ``cell_incomplete`` (planned families lack audited outcomes: no probability),
  ``calibrated_unqualified`` and ``calibrated_qualified`` (complete audited
  denominator; the point estimate is descriptive, qualification is reported).
  A known zero is a known value; unknown is never zero.
* Cost inputs stay distinct: ``measured`` total action time in the requested
  metric, ``proxy`` (another metric, never ranked), ``zero`` (never free) and
  ``unknown``.
* Selection yields at most one action by weighted gain per measured cost within
  the budget left after a synthesis reserve. It learns nothing about action
  success and grants no access; dispatch must recheck live authority.
"""

from dataclasses import dataclass
import math

from filemem.knowledge.calibration.cell_contract import IDENTITY_FIELDS, LABELS, THRESHOLDS, wilson
from filemem.knowledge.calibration.certification import CalibrationReliability, confidence_z
from filemem.knowledge.analysis.escalation import (
    MeasuredCost, SOURCE_RELIABILITY, rank_escalations,
)

_STATUSES = ("qualified", "unqualified", "incomplete")
_TOL = 1e-9

UNKNOWN_CELL = "unknown_cell"
CELL_INCOMPLETE = "cell_incomplete"
CALIBRATED_UNQUALIFIED = "calibrated_unqualified"
CALIBRATED_QUALIFIED = "calibrated_qualified"


def _fail(message):
    raise ValueError(message)


@dataclass(frozen=True)
class CellCertificate:
    cell_id: str
    identity: tuple
    status: str
    qualified: bool
    audited_families: int
    planned_families: int
    counts: tuple
    entailment_lcb: float
    contradiction_ucb: float
    blockers: int

    @classmethod
    def from_assessment(cls, cell_id, identity, assessment):
        """Validate an ``assess_cell`` result bound to one exact identity."""
        if not isinstance(cell_id, str) or not cell_id:
            _fail("cell id must be non-empty text")
        if (type(identity) is not tuple or len(identity) != len(IDENTITY_FIELDS)
                or any(not isinstance(v, str) or not v for v in identity)):
            _fail("cell identity must be the complete exact identity tuple")
        if not isinstance(assessment, dict):
            _fail("assessment must be an assess_cell output")
        try:
            counts = assessment["counts"]
            n = assessment["audited_families"]
            planned = assessment["planned_families"]
            status = assessment["status"]
            qualified = assessment["qualified"]
            lcb = assessment["entailment_lcb"]
            ucb = assessment["contradiction_ucb"]
            blockers = assessment["blockers"]
        except KeyError as exc:
            raise ValueError(f"assessment lacks {exc.args[0]}") from None
        if (not isinstance(counts, dict) or set(counts) != set(LABELS)
                or any(type(counts[k]) is not int or counts[k] < 0 for k in LABELS)):
            _fail("assessment counts must be the three outcome counts")
        if type(n) is not int or n != sum(counts.values()):
            _fail("audited family count must equal the outcome counts")
        if type(planned) is not int or planned < n or not isinstance(blockers, list):
            _fail("planned families and blockers are inconsistent")
        if status not in _STATUSES or type(qualified) is not bool:
            _fail("unknown assessment status")
        if qualified != (status == "qualified") or (status == "incomplete") != (
                bool(blockers) and not qualified):
            _fail("assessment status contradicts its qualification and blockers")
        z = confidence_z(THRESHOLDS["confidence_level"])
        want_lcb = wilson(counts["entailed"], n, z)[0]
        want_ucb = wilson(counts["contradicted"], n, z)[1]
        if (type(lcb) not in (int, float) or type(ucb) not in (int, float)
                or abs(lcb - want_lcb) > _TOL or abs(ucb - want_ucb) > _TOL):
            _fail("assessment bounds do not follow from its counts")
        thresholds = THRESHOLDS
        if qualified and (n < thresholds["min_audited_independent_families_per_cell"]
                          or lcb < thresholds["entailment_lcb_min"]
                          or ucb > thresholds["contradiction_ucb_max"]):
            _fail("qualified assessment does not meet the frozen thresholds")
        return cls(cell_id, identity, status, qualified, n, planned,
                   tuple(counts[k] for k in LABELS), float(lcb), float(ucb), len(blockers))


class CellRegistry:
    """Immutable exact-identity map of validated cell certificates."""

    def __init__(self, certificates):
        cells, ids = {}, set()
        for cert in certificates:
            if not isinstance(cert, CellCertificate):
                _fail("registry entries must be validated certificates")
            if cert.identity in cells or cert.cell_id in ids:
                _fail("duplicate exact cell")
            cells[cert.identity] = cert
            ids.add(cert.cell_id)
        self._cells = cells

    def __len__(self):
        return len(self._cells)

    def certificate(self, identity):
        return self._cells.get(identity) if type(identity) is tuple else None

    def reliability(self, identity):
        """Descriptive audited-family reliability, or None when unknown/incomplete."""
        cert = self.certificate(identity)
        if cert is None or cert.status == "incomplete":
            return None
        n = cert.audited_families
        counts = dict(zip(LABELS, cert.counts))
        thresholds = THRESHOLDS
        z = confidence_z(thresholds["confidence_level"])
        return CalibrationReliability(
            identity=cert.identity, estimand=SOURCE_RELIABILITY,
            n_independent_sources=n, n_entailed=counts["entailed"],
            n_contradicted=counts["contradicted"], n_undetermined=counts["undetermined"],
            p_entailed=counts["entailed"] / n,
            p_entailed_ci=wilson(counts["entailed"], n, z),
            p_contradicted=counts["contradicted"] / n,
            p_contradicted_ci=wilson(counts["contradicted"], n, z),
            confidence_level=thresholds["confidence_level"],
            level="certified" if cert.qualified else "indicative",
            meets_sample_floor=n >= thresholds["min_audited_independent_families_per_cell"],
        )


def classify_reliability(registry, identity):
    """Name the reliability input without turning unknown into a number."""
    cert = registry.certificate(identity) if isinstance(registry, CellRegistry) else None
    if cert is None:
        return UNKNOWN_CELL
    if cert.status == "incomplete":
        return CELL_INCOMPLETE
    return CALIBRATED_QUALIFIED if cert.qualified else CALIBRATED_UNQUALIFIED


def classify_cost(cost, metric):
    """measured | proxy | zero | unknown; only ``measured`` may enter ranking."""
    if isinstance(cost, MeasuredCost):
        return "measured" if cost.metric == metric else "proxy"
    if type(cost) in (int, float):
        try:
            finite = math.isfinite(cost)
        except OverflowError:
            finite = False
        if not finite or cost < 0:
            return "unknown"
        return "zero" if cost == 0 else "measured"
    return "unknown"


@dataclass(frozen=True)
class PolicyDecision:
    selected: object
    assessments: tuple
    remaining_after_reserve_ms: float
    synthesis_reserve_ms: float
    ranking: object

    def receipt(self):
        return {"policy": "calibrated-gain-per-measured-cost-v1",
                "synthesis_reserve_ms": self.synthesis_reserve_ms,
                "remaining_after_reserve_ms": self.remaining_after_reserve_ms,
                **self.ranking.receipt()}


def select_calibrated_action(claims, actions, *, remaining_ms, synthesis_reserve_ms):
    """Choose at most one action; the caller re-evaluates after executing it."""
    for value in (remaining_ms, synthesis_reserve_ms):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            _fail("budget and reserve must be finite and non-negative")
    left = max(0., remaining_ms - synthesis_reserve_ms)
    ranking = rank_escalations(claims, actions, remaining_budget=left,
                               cost_metric="action_wall_ms",
                               probability_estimand=SOURCE_RELIABILITY)
    return PolicyDecision(ranking.selected, ranking.assessments, left,
                          float(synthesis_reserve_ms), ranking)


__all__ = ["CALIBRATED_QUALIFIED", "CALIBRATED_UNQUALIFIED", "CELL_INCOMPLETE",
           "CellCertificate", "CellRegistry", "PolicyDecision", "UNKNOWN_CELL",
           "classify_cost", "classify_reliability", "select_calibrated_action"]
