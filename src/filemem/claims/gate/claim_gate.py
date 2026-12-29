"""Application-owned fail-closed claim gate, not a proof of factual truth."""

import copy
import hashlib
import json
import re
from filemem.errors import FileMemError
from filemem.knowledge.evidence.observations import _quote_key
from filemem.knowledge.calibration.certification import CERTIFIED, INDICATIVE
from filemem.claims import review as claim_review
from filemem.claims import diagnostics as claim_diagnostics
from filemem.agent.planning import task_control
from filemem.claims.ledger import (
    INSUFFICIENT,
    MAX_VERIFIER_SECONDS,
    MODEL_SUPPORT,
    UNVERIFIED_DRAFT_PREFIX,
)
from filemem.claims.ledger import json_objects
from filemem.claims.gate.shape import LedgerShapeChecks
from filemem.claims.gate.adaptive import AdaptiveSupport
from filemem.claims.gate.escalation import SupportEscalation
from filemem.claims.gate.advisory import AdvisoryReview
from filemem.claims.gate.verification import SupportVerification


class ClaimGate(
    LedgerShapeChecks,
    AdaptiveSupport,
    SupportEscalation,
    AdvisoryReview,
    SupportVerification,
):
    def __init__(self, run):
        self.run = run
        # Strict mode is independent of model self-classification. Only small,
        # exact conversational greetings skip this evidence-grounded gate.
        greeting = bool(re.fullmatch(r"\s*(?:hi|hello|hey|thanks|thank you)[!.\s]*", run.question, re.I))
        self.enabled = run.settings["harness.claim_admissibility"] in {"strict", "evidence_review"} and not greeting
        self.cache = {}
        self.result = None
        # A prior submission is an untrusted revalidation candidate, never a
        # retained verdict or reusable memory. No model-review replay on salvage.
        self.last_supported_submission = None
        self.escalated = set()
        self.escalation_actions = set()
        self.escalation_round = None
        self.escalation_progress = frozenset()
        self.escalated_evidence_ids = []
        self.support_search_attempted = False
        self.support_evidence_ids = []
        self.verification_calls = 0
        self.review_seconds = 0.0
        self.review_failed = False
        self.review_failure_kind = None
        self.review_timed_out = set()
        # (producer, claim type) -> [supported, unsupported] reviewer verdicts.
        self.producer_outcomes = {}
        self.review_attempts = set()
        self.review_verdicts = {}  # Same-run only; never checkpoint authority.
        self.review_complete_signatures = set()
        self.semantic_findings = []
        self.semantic_findings_context = None
        self.last_action_completed = False
        # Operations completed by the latest validation's escalation. Only a
        # content acquisition (not discovery search) may close tools for the
        # following synthesis turn.
        self.last_completed_operations = []
        self.escalation_results = []
        self.verified_task_claims = []
        self.verified_set_claims = []
        # Authority-free aids, rebuilt per validation: navigation hints for the
        # model's correction prompt and deterministic ledger normalizations.
        self.correction_hints = []
        self.ledger_repairs = []
        self.hint_cache = {}

    def add_hint(self, claim, reason):
        """Record bounded navigation text; never rewrites or admits the claim."""
        if len(self.correction_hints) >= claim_diagnostics.MAX_HINTS:
            return
        labels = [ref["label"] for ref in claim.get("evidence", [])
                  if isinstance(ref, dict) and "label" in ref]
        try:
            text = claim_diagnostics.correction_hint(claim, reason, labels)
        except (TypeError, ValueError, KeyError):
            text = None
        used = sum(len(h["hint"]) for h in self.correction_hints)
        if text and used + len(text) <= claim_diagnostics.MAX_HINT_BYTES:
            self.correction_hints.append(
                {"claim_index": claim.get("index"), "reason": reason, "hint": text})

    def reject(self, reason):
        return {"status": "insufficient", "answer": INSUFFICIENT, "claims": [],
                "reason": reason, "complete": False, "gaps": [],
                "verifier": "not_a_truth_guarantee"}

    @property
    def advisory_review(self):
        """Advisory gates with a content reviewer: bookkeeping faults go to review.

        Representation/quote-shape, claim-type and literal-notation faults do
        not drop a claim; the model reviewer still decides entailment and any
        claim admitted this way is marked as such in its certificate.
        """
        return (self.run.settings.get("harness.publication_gates", "advisory") == "advisory"
                and self.run.settings.get("harness.strict_verifier", "deterministic")
                in {"model", "semantic_once", "semantic_adaptive"})

    @property
    def model_review_enabled(self):
        return (self.run.settings["harness.claim_admissibility"] == "evidence_review"
                or self.run.settings.get("harness.strict_verifier", "deterministic") in {"model", "semantic_once", "semantic_adaptive"})

    @property
    def review_time_limits(self):
        if self.run.settings.get("harness.strict_verifier") == "semantic_adaptive":
            return claim_review.semantic_review_limits(self.run.settings)
        return MAX_VERIFIER_SECONDS, MAX_VERIFIER_SECONDS

    @staticmethod
    def gap(claim, reason):
        actions = {
            "representation_or_quote_not_certified": "Read the exact supporting range or inspect the required locus; do not relabel the claim to bypass its representation requirements.",
            "unsupported_numeric_literal": "Read the range containing this value. Unsupported computed numbers require a computation certificate, not a new assertion.",
            "unsupported_quoted_literal": "Read the exact supporting range. Quoted names or phrases must occur in the cited evidence.",
            "unsupported_date_literal": "Read the exact supporting range. Dates must occur in the cited evidence.",
            "support_not_verified": "Search for direct support or counterevidence, then read the relevant range. Omit or revise the claim if unsupported.",
            "type_not_verified": "Correct the claim type and acquire its required representation; do not downgrade its meaning.",
            "review_unavailable": "Support review did not complete. Retain independently checked findings and report this operational gap; do not infer missing evidence or replay failed processing.",
        }
        return {"claim_index": claim["index"], "claim_type": claim["claim_type"],
                "reason": reason, "evidence": claim["evidence"],
                "next_action": actions.get(reason, "Recollect the exact set and cite every live operand; keep the stated record scope and do not infer the owner or population.")}

    _CLAIM_KEYS = ("text", "claim_type", "evidence", "quote", "set_id", "basis", "qualification", "referent")

    def parse(self, raw):
        if not isinstance(raw, str) or len(raw) > 32000:
            return None
        self.partial_submission_gaps = []
        for submission in json_objects(raw):
            self.ledger_repairs = []
            try:
                return self._adapt(copy.deepcopy(submission))
            except (ValueError, TypeError, KeyError, RecursionError, FileMemError):
                if self.run.claim_repair_used:
                    recovered = self._checked_siblings(submission)
                    if recovered:
                        return recovered
                continue
        self.ledger_repairs = []
        return None

    # Prior mean of p(m, r, t) by certification level; reviewer verdicts
    # update it as Beta pseudo-counts. A ranking input, never support.
    PRIOR_MEANS = {CERTIFIED: .9, INDICATIVE: .5}

    PRIOR_ABSENT = .05

    PRIOR_STRENGTH = 2

    # Discovery returns native R1 observations; its prior is their best level.
    R1_TEXT_PRODUCERS = ("builtin.utf8", "builtin.pdf", "builtin.docx", "builtin.pptx",
                         "builtin.xlsx", "builtin.csv", "builtin.eml", "builtin.ics")

    def validate(self, raw):
        self.run.tracing.event("validate", "started", "validate")
        try:
            result = self._validate(raw)
        except BaseException as exc:
            self.run.tracing.event("validate", "failed", "validate",
                               reason_codes=[getattr(exc, "code", "other")])
            raise
        self.run.tracing.event("validate", result["status"] if result["status"] in {
            "admitted", "partial", "rejected", "insufficient"} else "completed", "validate",
            claims=len(result.get("claims", [])), gaps=len(result.get("gaps", [])),
            reason_codes=[g.get("reason") for g in result.get("gaps", [])],
            verifier_mode="model" if self.model_review_enabled else "deterministic",
            review_calls=self.verification_calls)
        return result

    def _validate(self, raw):
        run = self.run
        run.check(rehash=True)
        self.verified_task_claims = []
        self.verified_set_claims = []
        self.last_action_completed = False
        self.last_completed_operations = []
        signature = hashlib.sha256(json.dumps([
            raw, run.claim_repair_used, run.settings.get("harness.strict_verifier", "deterministic"),
            run.settings.get("harness.strict_partial_synthesis", "off"),
            [(e.id, e.version, e.text, list(e.certifies)) for e in run.evidence.values()],
            run.obligations, run.plan_missing_requirements,
            sorted(run.task_state.get("opened_documents", [])),
            [(r.get("strict_set_support"), r.get("set_id"), r.get("offset"),
              r.get("next_offset"), r.get("complete"), r.get("superseded"))
             for r in run.coverage_receipts],
        ], sort_keys=True).encode()).hexdigest()
        if (signature in self.cache and not (
                self.cache[signature].get("reason") == "invalid_claim_ledger"
                and self.last_supported_submission and run.claim_repair_used)):
            self.result = self.cache[signature]
            self.correction_hints = list(self.hint_cache.get(signature, []))
            self.verified_task_claims = [claim for claim in self.result.get("claims", [])
                                        if claim.get("support") in {*MODEL_SUPPORT, "deterministic_exact_support"}]
            self.verified_set_claims = [claim for claim in self.result.get("claims", [])
                                       if claim["claim_type"] == "AGGREGATE"
                                       and claim.get("support") != "submitted_claim_unverified"]
            return self.result
        self.correction_hints = []
        claims = self.parse(raw)
        recovered_submission = False
        if (claims is None and run.claim_repair_used and not self.model_review_enabled
                and self.last_supported_submission):
            claims = self.parse(self.last_supported_submission)
            recovered_submission = bool(claims)
            if recovered_submission:
                run.trace.append({"event": "prior_findings_revalidation", "cached_verdict_used": False})
        if (claims and len(claims) == 1 and not run.obligations
                and not self.model_review_enabled
                and not run.task_state.get("reason")
                and not run.task_state.get("planning_incomplete")
                and claims[0]["claim_type"] == "TEXT-VERBATIM"
                and claims[0]["assessment"].get("status") == "supported_quote"
                and len(claims[0]["text"]) <= 200
                and _quote_key(claims[0]["text"]) == _quote_key(claims[0].get("quote") or "")):
            # Materialize the already-submitted typed lookup, without a model
            # call or an inferred type. This is not a pre-retrieval plan.
            claim = claims[0]
            run.plan.update({"obligations": [{
                "claim": claim["text"], "claim_type": claim["claim_type"],
                "route": "literal", "status": "satisfied",
                "support_labels": sorted({r["label"] for r in claim["evidence"]}),
                **({"support_quote": claim["quote"]} if claim.get("quote") else {}),
            }]})
            run.obligations[0]["origin"] = "simple_submission_not_prior_plan"
        if claims is None:
            result = {**self.reject("invalid_claim_ledger"),
                      "submission_issues": self._submission_feedback(raw)}
            run.trace.append({
                "event": "claim_submission_rejected", "reason": "invalid_claim_ledger",
                "issues": [{key: value for key, value in issue.items()
                            if key in {"reason", "claim_index", "reference_index", "label", "detail"}}
                           for issue in result["submission_issues"]],
            })
        elif not claims:
            result = self.reject("model_abstained")
            fallback = getattr(run, "unverified_draft_after_abstention", None)
            draft = fallback() if callable(fallback) else None
            if draft:
                # Advisory gates: keep the cited draft, explicitly unverified,
                # instead of turning a format-turn abstention into no answer.
                result = {**result, "status": "partial", "reason": "unverified_draft_after_abstention",
                          "answer": UNVERIFIED_DRAFT_PREFIX + draft,
                          "gaps": [{"reason": "model_abstained_in_format_correction",
                                    "next_action": "The draft was not bound to a claim ledger; "
                                                   "treat every statement as unverified."}]}
                run.trace.append({"event": "unverified_draft_published", "after": "model_abstained"})
        else:
            ready, gaps = [], list(getattr(self, "partial_submission_gaps", []))
            question_work = task_control.question_work(run)
            if question_work:
                gaps.append({"reason": "incomplete_task_coverage", "requirements": question_work[:12],
                             "omitted_requirements": max(0, len(question_work) - 12),
                             "assessment": "acquisition_needed_not_semantic_completion"})
            if recovered_submission:
                gaps.append({"reason": "latest_submission_invalid",
                             "next_action": "Only rechecked prior findings retained; the later draft was not published."})
            for claim in claims:
                if claim["assessment"]["status"] == "unmet":
                    gaps.append(self.gap(claim, (
                        claim["assessment"]["reasons"][0] if claim["claim_type"] == "AGGREGATE"
                        else "representation_or_quote_not_certified")))
                    if "quote_not_found" in claim["assessment"].get("reasons", []):
                        self.add_hint(claim, "quote_not_found")
                elif (claim["assessment"]["status"] == "record_scoped"
                      and claim["text"] == claim["assessment"].get("canonical_statement")):
                    # Calculation/filter literals here are application output;
                    # submitted prose still goes to the independent verifier.
                    ready.append(claim)
                elif claim["assessment"]["status"] in {"parametric", "qualified_observation"}:
                    ready.append(claim)
                else:
                    failure = next((reason for check, reason in (
                        (self._quoted_literals_grounded, "unsupported_quoted_literal"),
                        (self._date_literals_grounded, "unsupported_date_literal"),
                        (self._numbers_grounded, "unsupported_numeric_literal")) if not check(claim)), None)
                    mode = run.settings.get("harness.strict_verifier")
                    # Advisory gates send a paraphrased quote to review when its
                    # numbers/dates are grounded or would themselves need review;
                    # a same-unit contradiction still refuses deterministically.
                    if failure and (self.literal_review_route(claim, mode) == "semantic_required"
                                    or (self.advisory_review and failure == "unsupported_quoted_literal"
                                        and self.literal_review_route(claim, mode, check_quotes=False)
                                        in {"literal_checks_passed", "semantic_required"})):
                        claim["literal_review_required"] = failure
                        run.trace.append({"event": "claim_literal_review_routed", "claim_index": claim.get("index"),
                                          "reason": failure, "authority": "none_requires_semantic_support"})
                        ready.append(claim)
                    elif failure:
                        gaps.append(self.gap(claim, failure))
                        self.add_hint(claim, failure)
                        # Preserve an independently literal excerpt, never the
                        # failing assertion or its obligation binding. No model
                        # reviewer may overrule this deterministic refusal.
                        if (run.settings.get("harness.strict_verifier", "deterministic") == "deterministic"
                                and claim["claim_type"] == "SPEECH"):
                            from filemem.claims.strict_support import literal_quote_items
                            if literal_quote_items(claim, claim.get("quote")):
                                claim["_literal_only"] = True
                                ready.append(claim)
                    else:
                        ready.append(claim)
            if not ready:
                result = {**self.reject(gaps[0]["reason"]), "gaps": gaps}
            elif (run.settings.get("harness.strict_verifier", "deterministic") == "model"
                  and run.calls >= run.settings["harness.max_steps"]):
                result = self.reject("verification_budget_exhausted")
            else:
                result = self._verify(ready, gaps)
        if run.settings.get("harness.strict_verifier") in {"semantic_once", "semantic_adaptive"}:
            result = self._retain_semantic_findings(result)
        if not claims and claims is not None:
            question_work = task_control.question_work(run)
            if question_work:
                result["gaps"] = [*result.get("gaps", []), {
                    "reason": "incomplete_task_coverage", "requirements": question_work[:12],
                    "omitted_requirements": max(0, len(question_work) - 12),
                    "assessment": "acquisition_needed_not_semantic_completion"}]
        if claims:
            if result.get("claims") and not recovered_submission:
                self.last_supported_submission = raw
            self._trace_claim_diagnostics(claims, result)
        # Semantic inability alone is not an acquisition request. A mixed
        # partial ledger may still have missing or incapable observations.
        acquisition_gap = any(
            {"missing_support", "representation_mismatch"}
            & set(claim.get("assessment", {}).get("reasons", []))
            for claim in claims or []
        )
        if (run.settings.get("harness.strict_verifier") == "semantic_adaptive"
                and result["status"] != "admitted" and not acquisition_gap
                and (self.verification_calls >= 3 or self.review_failed
                     or self.review_seconds >= self.review_time_limits[0])
                and not any(g.get("reason") == "review_unavailable" for g in result.get("gaps", []))):
            result["gaps"] = [*result.get("gaps", []), {"reason": "review_unavailable",
                "review_failure_kind": "adaptive_review_closed",
                "next_action": "Preserve checked findings and report unresolved scope; semantic-only acquisition cannot obtain another review in this run."}]
            run.trace.append({"event": "support_review_budget_closed", "review_calls": self.verification_calls,
                              "review_seconds_used": self.review_seconds,
                              "reason": "semantic_only_no_review_remaining"})
        deterministic_only = (result.get("reason") in {
            "deterministic_support_partial", "deterministic_support_unavailable"}
            and not acquisition_gap)
        if (claims is not None and result["status"] != "admitted" and not recovered_submission
                and not any(g.get("reason") == "review_unavailable" for g in result.get("gaps", []))
                and result.get("reason") not in {
                "support_verifier_failed", "support_verifier_unavailable", "verification_context_limit",
                "support_review_unavailable",
                "verification_budget_exhausted"} and (
                result.get("reason") != "support_or_coverage_not_verified" or result.get("gaps"))):
            pending = run.pending_obligations(result.get("answer"))
            if pending and not any(g.get("reason") == "unresolved_obligations"
                                   for g in result.get("gaps", [])):
                result["gaps"] = [*result.get("gaps", []), {
                    "reason": "unresolved_obligations", "obligations": pending,
                    "next_action": "Acquire support for the remaining typed requirements.",
                }]
            self._escalate(claims, result=result, acquisition_only=deterministic_only)
        # This verdict assessed the pre-action state. New evidence/pages must
        # be assessed afresh, not inherit a cached verdict for the old state.
        result = self._advisory_representation_review(claims, result)
        result = self._with_conclusion(raw, result)
        self.cache[signature] = self.result = result
        self.hint_cache[signature] = list(self.correction_hints)
        return result
