"""Publishing structured claim ledgers, and when to ask for one more round."""

import json

from filemem.agent.service import RunService
from filemem.claims.ledger import MAX_VERIFIER_SECONDS
from filemem.errors import FileMemError

_FINAL_REVIEW_REASONS = frozenset({
    "review_failed", "reviewer_unavailable", "review_context_limit", "review_budget_exhausted",
})
# These partial results change only when the application acquired something new.
_PARTIAL_UNTIL_NEW_EVIDENCE = frozenset({
    "deterministic_support_partial", "deterministic_support_unavailable",
    "unverified_draft_after_abstention",
})


class ClaimReview(RunService):
    """Publishing structured claim ledgers, and when to ask for one more round.

    Returning means the claim gate's result stands and is published, possibly as
    an explicit partial. Raising asks the model for another turn.
    """

    def review(self, answer):
        result = self.run.claim_gate.validate(answer)
        if self.run.settings["harness.claim_admissibility"] == "evidence_review":
            self._continue_evidence_review(result)
            return
        self._request_ledger_correction(result)
        self._request_more_evidence(result)

    def _continue_evidence_review(self, result):
        remaining = self.run.budget_status()
        format_only = result.get("reason") == "invalid_claim_ledger"
        format_room = format_only and remaining["seconds_remaining"] > MAX_VERIFIER_SECONDS
        may_continue = (
            result["status"] != "admitted"
            and self.run.claim_continuations < 1
            and (not self.run.finalizing or format_room)
            and remaining["model_calls_remaining"] >= 2
            and self.run.claim_gate.verification_calls < 2
            and result.get("reason") not in _FINAL_REVIEW_REASONS
        )
        if not may_continue:
            return
        self.run.claim_continuations += 1
        if format_only:
            raise FileMemError("Correct the claim ledger schema using current evidence; tools remain closed.",
                             "claim_submission_required", 1, details={"format_only": True})
        self.run.permit_citation_repair()
        raise FileMemError("Review found unsupported claims or incomplete coverage.",
                         "claim_evidence_required", 1)

    def _request_ledger_correction(self, result):
        """Allow one correction when the model answered in prose or broken JSON.

        The application supplies the exact label and locus bindings, so the
        retry can comply. Only opt-in model review needs a further step.
        """
        remaining = self.run.budget_status()
        review_steps = int(self.run.claim_gate.model_review_enabled)
        format_room = remaining["seconds_remaining"] > (MAX_VERIFIER_SECONDS if review_steps else 2)
        if (result["status"] == "admitted"
                or self.run.claim_repair_used
                or result.get("reason") != "invalid_claim_ledger"
                or (self.run.finalizing and not format_room)
                or remaining["model_calls_remaining"] < 1 + review_steps):
            return
        self.run.claim_repair_used = True
        # Opt-in: close tools for the correction, which asks for the JSON object
        # only, so that the provider can enforce the ledger schema.
        schema_turn = (
            self.run.settings.get("harness.ledger_correction_format", "json_schema") == "json_schema"
            and not self.run.planning_followup_required
            and not self.run.coverage_followup_required
        )
        self.run.ledger_schema_turn = schema_turn
        self.run.format_correction_turn = not self.run.finalizing
        raise FileMemError(
            "Strict claim submission required before publication (reason: "
            + result.get("reason", "invalid_claim_ledger") + ").",
            "claim_submission_required",
            1,
            details={"format_only": True} if self.run.finalizing or schema_turn else None,
        )

    def _request_more_evidence(self, result):
        """Let the model work on gaps while budget and new evidence justify it."""
        remaining = self.run.budget_status()
        acted = self.run.claim_gate.last_action_completed
        format_turn, self.run.format_correction_turn = self.run.format_correction_turn, False
        # A turn that only fixed the format closes tools, which marks it as
        # finalizing although budget may remain. Its ledger can still earn an
        # evidence continuation.
        finalizing = self.run.finalizing and not (
            format_turn and not self.run.budget.is_finalizing())
        if result["status"] != "admitted":
            self._trace_decision(result, remaining, acted, finalizing, format_turn)
        reserve = remaining.get("finalization_reserve_seconds", 0)
        review_steps = int(self.run.claim_gate.model_review_enabled)
        gaps = result.get("gaps") or []
        if (not gaps or any(gap.get("reason") == "review_unavailable" for gap in gaps)
                or (result.get("reason") in _PARTIAL_UNTIL_NEW_EVIDENCE and not acted)
                or finalizing
                or remaining["seconds_remaining"] <= reserve
                or remaining["model_calls_remaining"] < (1 if acted else 2) + review_steps
                or (remaining["tool_calls_remaining"] <= 0 and not acted)):
            return
        progress = self._progress_identity()
        if progress in self.run.claim_gap_states:
            return
        self.run.claim_gap_states.add(progress)
        self.run.claim_continuations += 1
        self.run.permit_citation_repair()
        # Close tools only after the controller acquired content. A discovery
        # search returns candidates, so the model must stay able to open them.
        content_acquired = any(
            operation != "search" for operation in self.run.claim_gate.last_completed_operations)
        synthesize = (
            acted and content_acquired and bool(result.get("claims"))
            and self.run.settings.get("harness.ledger_correction_format") == "json_schema"
        )
        if synthesize:
            self.run.ledger_schema_turn = True
        raise FileMemError(
            "Acquire evidence for unresolved claims."
            + (" A bounded local search result is available for review."
               if self.run.claim_gate.support_evidence_ids else ""),
            "claim_evidence_required", 1,
            details={"structured_synthesis": True} if synthesize else None,
        )

    def _trace_decision(self, result, remaining, acted, finalizing, format_turn):
        """Record, without content, why a continuation was or was not offered."""
        gaps = result.get("gaps") or []
        self.run.trace.append({
            "event": "claim_continuation_decision",
            "status": result["status"], "reason": result.get("reason"),
            "gaps": len(gaps),
            "gap_reasons": sorted({str(gap.get("reason")) for gap in gaps})[:6],
            "finalizing": bool(finalizing), "format_turn": bool(format_turn),
            "observed_action": bool(acted),
            "seconds_remaining": round(remaining["seconds_remaining"], 1),
            "reserve": remaining.get("finalization_reserve_seconds", 0),
            "model_calls_remaining": remaining["model_calls_remaining"],
            "tool_calls_remaining": remaining["tool_calls_remaining"],
            "continuations": self.run.claim_continuations,
        })

    def _progress_identity(self):
        """Identify what was acquired so far.

        Only source observations and set pages buy a continuation. Rephrasing an
        unsupported assertion, new gaps or a new plan are not evidence.
        """
        return json.dumps([
            sorted((item.id, item.version) for item in self.run.evidence.values()),
            sorted(self.run.task_state.get("opened_documents", [])),
            sorted({(str(receipt.get("set_id")), str(receipt.get("offset")))
                    for receipt in self.run.coverage_receipts if not receipt.get("superseded")}),
        ], sort_keys=True)
