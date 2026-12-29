"""Deciding whether a drafted answer may be published."""

import re

from filemem.agent.planning import task_control
from filemem.agent.answers.wording.coverage import is_bounded_abstention
from filemem.agent.answers.draft import DraftAnswer
from filemem.agent.answers.gates import soft_gate_error
from filemem.agent.service import RunService
from filemem.claims.citations import citation_labels, validate_citations
from filemem.errors import FileMemError


class AnswerPublication(RunService):
    """Deciding whether a drafted answer may be published."""

    def is_strict_salvage(self):
        return (
            self.run.settings.get("harness.publication_gates", "advisory") == "advisory"
            and self.run.claim_gate.enabled
        )

    def _advisory_gates_active(self):
        return (
            self.run.settings.get("harness.publication_gates", "advisory") == "advisory"
            and self.run.settings["harness.claim_admissibility"] == "citation_only"
            and not self.run.claim_gate.enabled
        )

    def validate_answer(self, answer, *, waive_soft=False):
        """Publication gate.

        Hard checks (live access, state, label identity, answer size) always
        block. Under advisory gates, completeness/precision heuristics are
        guidance: each is raised once so the model can act on it, then a later
        occurrence is recorded as an unresolved advisory and publication
        proceeds. ``waive_soft`` skips the guidance turn (salvage paths).
        """
        if isinstance(answer, str) and answer.strip():
            self.run.last_answer_draft = answer
            if not answer.lstrip().startswith(("{", "```")):
                self.run.last_prose_draft = answer
        try:
            return self._validate_answer_gates(answer)
        except FileMemError as exc:
            if not (self.run._advisory_gates_active() and soft_gate_error(exc)):
                raise
            details = exc.details if isinstance(exc.details, dict) else {}
            key = (exc.code, str(details.get("reason") or str(exc)[:48]))
            if not waive_soft and key not in self.run.advisory_gate_nudges:
                self.run.advisory_gate_nudges.add(key)
                raise
            self._validate_answer_minimal(answer)
            self.run.advisory_gate_nudges.add(key)
            waiver = {"code": exc.code, "reason": details.get("reason"),
                      "message": str(exc)[:240]}
            if waiver not in self.run.advisory_gate_waivers:
                self.run.advisory_gate_waivers.append(waiver)
                self.run.trace.append({"model_step": self.run.calls,
                                   "event": "publication_gate_advisory", **waiver})
            return None

    def unverified_draft_after_abstention(self):
        """Strict + advisory gates: the cited prose draft a format turn abstained on.

        A model that wrote a cited answer and then returned
        ``{"outcome":"insufficient"}`` in the tools-closed format-only
        correction did not assess new evidence; small models take that branch
        because it is the shortest valid schema. Return the draft (unknown labels
        dropped) for publication as an explicitly unverified partial, or None.
        """
        if not (
            self.run.settings.get("harness.publication_gates", "advisory") == "advisory"
            and self.run.settings["harness.claim_admissibility"] == "strict"
            and self.run.claim_repair_used
        ):
            return None
        draft = self.run.last_prose_draft
        if not draft or is_bounded_abstention(draft):
            return None
        return self.run.sanitize_answer_draft(draft)

    def _validate_answer_minimal(self, answer):
        """Checks that are never advisory: size and citation label identity."""
        self._require_text(answer)
        content_labels = self.run.ledger.content_labels()
        required = bool(content_labels) and not is_bounded_abstention(answer)
        validate_citations(answer, set(self.run.labels.values()), required)

    def sanitize_answer_draft(self, answer):
        """Drop citation labels that name no evidence in this run.

        Unknown labels are an identity error, not a claim about content; the
        remaining text keeps its valid labels. Returns None when nothing
        citable remains.
        """
        if not isinstance(answer, str) or not answer.strip():
            return None
        try:
            cited = citation_labels(answer)
        except FileMemError:
            return None
        known = set(self.run.labels.values())
        unknown = cited - known
        if unknown:
            def strip(match):
                kept = [v.strip() for v in match.group(1).split(",")
                        if v.strip().isdigit() and int(v.strip()) not in unknown]
                return "[" + ", ".join(kept) + "]" if kept else ""
            answer = re.sub(r"(?<![\w\\])\[(\d+(?:\s*,\s*\d+)*)\]", strip, answer)
        if not (citation_labels(answer) & known):
            return None
        return answer.strip()

    def _validate_answer_gates(self, answer):
        """Run every check in order; the first failure is reported to the model."""
        run = self.run
        run.check(rehash=True)
        self._close_format_correction()
        draft = DraftAnswer(answer, run)
        run.reading_checks.check_named_source()
        run.reading_checks.check_announced_reading(draft)
        run.reading_checks.check_pattern_sources(draft)
        if run.settings["harness.claim_admissibility"] == "strict":
            task_control.require_plan(run)
        if run.claim_gate.enabled:
            run.claim_review.review(answer)
            return
        self._require_text(answer)
        content_labels = run.ledger.content_labels()
        run.reading_checks.check_marked_pages()
        run.answer_evidence.check_calendar_timezones(answer)
        run.answer_evidence.check_metadata_only_claims(answer)
        if not draft.citations and draft.abstains:
            # Saying that the evidence cannot establish an answer is a valid
            # outcome and must not be forced to carry an arbitrary citation.
            run.set_checks.check_abstention(run.profile_checks.has_partial_set())
            run.profile_checks.check_abstention(draft)
            return
        run.profile_checks.check_candidate_set(draft)
        self._check_citation_identity(draft, content_labels)
        run.date_checks.check(answer)
        run.amount_check.check(draft)
        self._require_recorded_plan()
        run.set_checks.check_pages(draft)
        run.profile_checks.check_members(draft)
        run.set_checks.check_exhaustive_answer(draft)
        run.escalation.pptx_promotion_gate(answer)
        self._check_obligations(answer)
        run.reading_checks.check_absence_was_looked_up(draft, content_labels)
        run.reading_checks.check_unseen_visuals(draft)
        run.answer_evidence.check_source_identity(answer)
        if draft.is_profile_partial:
            run.trace.append({"event": "profile_partial_publication", "model_step": run.calls,
                              "coverage": "incomplete", "cited_content_units": len(draft.citations),
                              "support_review": "citation_only"})

    def _close_format_correction(self):
        """Recompute whether the run is ending after a turn that only fixed the format.

        That turn closed the tools, which is not the same as an exhausted run.
        Neither a provider response nor a claim may reopen them.
        """
        if not self.run.format_correction_pending:
            return
        self.run.format_correction_pending = False
        self.run.finalizing = False
        self.run.finalizing = self.run.budget_status()["finalizing"]
        self.run.trace.append({"event": "format_correction_checked",
                               "budget_finalizing": self.run.finalizing})

    @staticmethod
    def _require_text(answer):
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 32000:
            raise FileMemError(
                "Model returned empty or oversized answer.", "provider_error", 1
            )

    def _check_citation_identity(self, draft, content_labels):
        """Citations must name content evidence of this run."""
        if draft.citations & (set(self.run.labels.values()) - content_labels):
            raise FileMemError(
                "Directory listings are metadata, not file-content citations. "
                "For a content question, call read_file, read_document or search "
                "and cite the returned positive line ranges. For a listing-only "
                "answer, report observed metadata without numbered citations. "
                "Reason: citation_metadata_only.",
                "invalid_citations", 1,
            )
        if (self.run.coverage_receipts and self.run.plan.is_required()
                and not draft.citations and not draft.abstains):
            raise FileMemError(
                "A set/profile answer requires at least one content citation. "
                "Read selected source units before publishing projection-derived claims.",
                "invalid_citations",
                1,
            )
        validate_citations(draft.text, content_labels, bool(content_labels))

    def _require_recorded_plan(self):
        if (self.run.plan.is_required() and not self.run.obligations
                and not self.run.plan_check_completed and not self.run.finalizing):
            raise FileMemError(
                "This question requires a bounded claim plan before finalizing: "
                "identify the candidate set, required fidelity and coverage.",
                "task_plan_required",
                1,
            )

    def _check_obligations(self, answer):
        """Every planned obligation needs a cited observation of the required kind.

        This check is structural. It does not prove that the evidence supports
        the statement, but it stops a model from marking an unsupported
        obligation as met without one bounded recovery attempt.
        """
        run = self.run
        if not run.obligations:
            return
        if run.plan_missing_requirements and not run.finalizing:
            raise FileMemError(
                "The recorded plan omits explicit numbered or bulleted user requirements; "
                f"add {run.plan_missing_requirements} obligation(s) before finalizing.",
                "admissibility_required",
                1,
            )
        unresolved = run.pending_obligations(answer)
        if unresolved and not run.finalizing and not run.admissibility_check_completed:
            detail = "; ".join(
                f"{item['id']}: {', '.join(item['support_check']) or 'unresolved'}"
                for item in unresolved
            )
            raise FileMemError(
                "Answer is not admissible for the recorded claim plan: " + detail,
                "admissibility_required",
                1,
            )
