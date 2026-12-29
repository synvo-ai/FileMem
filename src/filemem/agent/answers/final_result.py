"""The published result: answer, citations, open obligations and run facts."""

import copy
from dataclasses import asdict

from filemem.agent.service import RunService
from filemem.claims.citations import citation_labels
from filemem.claims.ledger import canonical_evidence, locus
from filemem.agent.planning.plan_demands import bind_plan

_GATE_OUTCOMES = {"admitted": "answered", "partial": "partial", "insufficient": "insufficient"}


class FinalResult(RunService):
    """The published result: answer, citations, open obligations and run facts."""

    def build(self, answer, strategy, *, repaired, has_partial_profile):
        """Describe a validated answer; the caller holds the application lock."""
        is_gated = self.run.claim_gate.enabled
        citations = self._citations(answer)
        obligations = copy.deepcopy(self.run.obligations)
        for item in obligations:
            self.run.obligation_support.check(item, answer)
        unresolved = self._unresolved(obligations, has_partial_profile)
        if is_gated:
            outcome = _GATE_OUTCOMES[self.run.claim_gate.result["status"]]
        elif unresolved:
            outcome = "partial" if citations else "insufficient"
        else:
            outcome = "answered"
        if is_gated and outcome == "insufficient":
            status = "insufficient_evidence"
        elif outcome == "partial" and (
                is_gated or has_partial_profile or self.run.profile_navigation_unmet):
            status = "partial"
        else:
            status = "completed" if citations else "no_matching_evidence"
        return {
            "answer": answer,
            "admissibility": self.run.claim_gate.result if is_gated else {"status": "not_assessed"},
            "citations": citations,
            "session": self.run.session,
            "session_retained": self.run.retained,
            "run_id": self.run.id,
            "parent_run": self.run.parent_run,
            "status": status,
            "outcome": outcome,
            "failure_class": None,
            "obligations": self._obligations(obligations, unresolved),
            "validation": self._validation(outcome, obligations, unresolved),
            "revision": self.run.revision,
            "policies": self.run.knowledge.describe(),
            "certification": dict(self.run.certification_snapshot),
            "prompts": self.run.prompt_manifest,
            "agent": {
                "strategy": getattr(strategy, "id", type(strategy).__name__),
                "model_steps": self.run.calls,
                "support_verification_calls": self.run.claim_gate.verification_calls,
                "automatic_escalations": len(self.run.claim_gate.escalation_actions),
                "claim_continuations": self.run.claim_continuations,
                "model_retries": self.run.model_retries,
                "tool_calls": self.run.tool_calls,
                "citation_repair": repaired,
                "finalization_reserve_used": self.run.finalizing,
                "compacted_observations": self.run.compacted_observations,
                "context_budget": self.run.context_budget,
            },
        }

    def _citations(self, answer):
        cited = citation_labels(answer)
        return [
            {"label": self.run.labels[item.id], **asdict(canonical_evidence(self.run, item)),
             **({"kind": "metadata", "locator": locus(item)}
                if item.start_line == item.end_line == 0 else {})}
            for item in self.run.evidence.values() if self.run.labels[item.id] in cited
        ]

    def _unresolved(self, obligations, has_partial_profile):
        unresolved = [item["id"] for item in obligations if item["status"] != "satisfied"]
        for is_open, name in (
            (self.run.plan_missing_requirements, "plan_requirements"),
            (has_partial_profile, "profile_coverage"),
            (self.run.profile_navigation_unmet, "profile_navigation"),
            (self.run.advisory_gate_waivers, "advisory_gates"),
        ):
            if is_open:
                unresolved.append(name)
        return unresolved

    def _obligations(self, items, unresolved):
        assessment = "not_assessed"
        if items:
            assessment = "incomplete" if unresolved else "structurally_bound"
        return {
            "items": items,
            "unresolved": unresolved,
            "coverage_receipts": copy.deepcopy(self.run.coverage_receipts),
            "advisory_gates": copy.deepcopy(self.run.advisory_gate_waivers),
            "plan_check": {
                "requirements": bind_plan(self.run.question, copy.deepcopy(self.run.obligations)),
                "atomicity": "not_semantically_verified",
                "explicit_requirements": self.run.plan_required_count,
                "planned_obligations": len(self.run.obligations),
                "missing_requirements": self.run.plan_missing_requirements,
                "method": "numbered_or_bulleted_user_requirements_bound_to_distinct_obligations",
            },
            "assessment": assessment,
            "coverage": (
                "Obligations are the model's proposed work "
                "items, validated and bounded by the "
                "application; a satisfied obligation is not "
                "proof of factual support."
            ) if items else None,
        }

    def _validation(self, outcome, obligations, unresolved):
        """Say in words what was checked and what was not."""
        if not self.run.claim_gate.enabled:
            text = "Each [n] points to a passage in your files. Whether that passage supports the sentence was not checked."
        elif outcome == "insufficient":
            text = "Your files did not support an answer well enough, so none was given."
        elif self.run.settings["harness.claim_admissibility"] == "evidence_review":
            text = ("The model reviewed whether the cited passages support and cover the answer. "
                    "This is not proof that the answer is true.")
        else:
            text = ("Each claim was checked against the passages it cites. The check can miss "
                    "mistakes; open the sources for anything important.")
        if not unresolved:
            return text
        open_items = "; ".join(
            f"{item['id']}: {item['claim']} ("
            + ", ".join(reason.replace("_", " ") for reason in item["support_check"] or [item["status"]])
            + ")"
            for item in obligations if item["id"] in unresolved)
        return f"{text} Not fully answered: {open_items}."
