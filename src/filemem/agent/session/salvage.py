"""Publishing the last usable draft when the time budget ends a run."""

from filemem.agent.service import RunService
from filemem.errors import FileMemError


class AnswerSalvage(RunService):
    """Publishing the last usable draft when the time budget ends a run.

    Only the wall-clock limit qualifies. Cancellation, changed state and every
    other failure still end the run without an answer.
    """

    def candidate(self, error):
        """Return a final candidate event, or None if nothing may be published."""
        if (
            error.code != "budget_exhausted"
            or "time budget exhausted" not in str(error)
            or self.run.salvage_publication
        ):
            return None
        if self.run.answer.is_strict_salvage():
            return self._checked_findings()
        if self.run._advisory_gates_active():
            return self._cited_draft()
        return None

    def _checked_findings(self):
        """Check an earlier accepted ledger again and publish what still holds.

        Without one, only the fixed "insufficient" outcome is published.
        """
        self.run.salvage_publication = True
        earlier = self.run.claim_gate.last_supported_submission
        if earlier and self._is_valid(earlier):
            status = self.run.claim_gate.result.get("status")
            if status in {"admitted", "partial"}:
                return self._publish(earlier, outcome="prior_findings_revalidated", status=status)
        return self._publish('{"outcome": "insufficient"}', outcome="insufficient")

    def _cited_draft(self):
        """Publish the last draft with its valid citations and a coverage notice."""
        draft = self.run.sanitize_answer_draft(self.run.last_answer_draft)
        if not draft:
            return None
        answer = (
            "Coverage is incomplete: the time budget ended before this answer "
            "was fully checked.\n\n" + draft
        )
        self.run.salvage_publication = True
        if not self._is_valid(answer):
            self.run.salvage_publication = False
            return None
        return self._publish(answer)

    def _is_valid(self, answer):
        try:
            self.run.validate_answer(answer, waive_soft=True)
        except FileMemError:
            return False
        return True

    def _publish(self, answer, **details):
        self.run.trace.append(
            {"model_step": self.run.calls, "event": "time_budget_salvage", **details})
        return {"type": "candidate", "answer": answer, "repaired": True}
