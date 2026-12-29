"""Deterministic checks that an answer stays within the bound evidence."""

import json
import re

from filemem.agent.answers.checks.temporal import temporal_tokens
from filemem.agent.planning.bound_obligation import COMPUTED_TYPES, is_number, operand_files
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.claims.literal_numbers import numeric_tokens

_MAX_VERIFIER_SUPPORT_CHARS = 18000


class AnswerGrounding(RunService):
    """Deterministic checks that an answer stays within the bound evidence.

    They cover quotes, numbers and dates. They do not decide whether a
    paraphrase follows from the evidence.
    """

    def reasons(self, bound, earlier_reasons):
        """Return what the answer states beyond its evidence."""
        reasons = []
        if bound.labels and not bound.labels & bound.cited_labels:
            reasons.append("support_not_cited")
        if bound.claim_type in COMPUTED_TYPES:
            reasons += self._number_reasons(bound)
            # The optional model check only adds doubt, and only to an
            # obligation that passed every deterministic check.
            if not reasons and not earlier_reasons and not self._verifier_agrees(bound):
                reasons.append("semantic_support_uncertain")
        elif bound.claim_type == "TEXT-VERBATIM":
            quotes = re.findall(r'"([^"\n]+)"|“([^”\n]+)”', bound.answer)
            support = bound.support_text.casefold()
            if any((first or second).casefold() not in support for first, second in quotes):
                reasons.append("verbatim_not_in_support")
        elif bound.claim_type == "EVENT":
            stated = set(temporal_tokens(bound.answer_without_citations))
            if stated - set(temporal_tokens(bound.support_text)):
                reasons.append("temporal_not_in_support")
        return reasons

    @staticmethod
    def _number_reasons(bound):
        """Check that numbers come from the evidence or from a computed value.

        A total needs a computed value or a complete count; some cited number
        does not support it. Every file that contributed must be cited.
        """
        reductions = bound.computed_reductions
        numeric = [reduction for reduction in reductions if is_number(reduction.get("value"))]
        computed = {token for reduction in numeric for token in numeric_tokens(str(reduction["value"]))}
        if bound.claim_type == "AGGREGATE":
            computed |= {token for count in bound.complete_counts for token in numeric_tokens(str(count))}
            allowed = computed
        else:
            allowed = computed | set(numeric_tokens(bound.support_text))
        stated = set(numeric_tokens(bound.answer_without_citations))
        cited_files = bound.files_of(bound.cited_labels)
        fully_cited = [operand_files(reduction) <= cited_files
                       for reduction in reductions if reduction.get("operands")]
        reasons = []
        if bound.has_computed_result and fully_cited and not any(fully_cited):
            reasons.append("compute_operand_not_cited")
        if stated - allowed:
            reasons.append("numeric_not_in_support")
        elif (not reasons and stated & computed
                and not all(operand_files(reduction) <= cited_files for reduction in numeric)):
            reasons.append("compute_operand_not_cited")
        return reasons

    def _verifier_agrees(self, bound):
        """Ask the optional model verifier once per run; agree when it is off."""
        settings = self.run.settings
        mode = settings["harness.claim_admissibility"]
        is_enabled = (
            settings.get("harness.semantic_verifier", False)
            and mode != "evidence_review"
            and (mode != "strict" or settings.get("harness.strict_verifier", "deterministic") == "model")
            and callable(getattr(self.run.gateway, "verify", None))
        )
        if not is_enabled:
            return True
        key = json.dumps(
            {"claim": bound.item["claim"], "support": sorted(bound.labels), "answer": bound.answer},
            sort_keys=True, ensure_ascii=False)
        if key not in self.run.verify_results and self.run.verify_calls < 1:
            self.run.verify_calls += 1
            self.run.verify_results[key] = self._verify(bound)
        verdict = self.run.verify_results.get(key)
        return not verdict or verdict.get("status") == "supported"

    def _verify(self, bound):
        support = "\n\n".join(
            f"[{self.run.labels.get(evidence.id)}] {evidence.text}" for evidence in bound.support
        )[:_MAX_VERIFIER_SUPPORT_CHARS]
        prompt = (
            "Claim:\n" + bound.item["claim"] + "\n\nAnswer:\n" + bound.answer
            + "\n\nBound evidence:\n" + support
        )
        try:
            verdict = self.run.app.provider_work(
                self.run.gateway.verify,
                {**self.run.settings, "_request_timeout": max(0.1, self.run.deadline - self.run.clock())},
                prompt,
                self.run.authorize_send,
                self.run.check_control,
            )
        except FileMemError:
            verdict = {"status": "uncertain", "reason": "verifier_failed"}
        self.run.check(rehash=True)
        if any(self.run.evidence.get(evidence.id) != evidence for evidence in bound.support):
            return {"status": "uncertain", "reason": "support_representation_changed"}
        return verdict
