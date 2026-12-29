"""Coverage rules for questions about recurring personal patterns."""

import re

from filemem.agent.answers.wording.coverage import (
    coverage_claim_text,
    has_coverage_disclosure,
    has_exhaustive_coverage_claim,
)
from filemem.agent.answers.wording.profiles import profile_scope_wording_issues
from filemem.agent.service import RunService


class ProfileCoverage(RunService):
    """Coverage rules for questions about recurring personal patterns."""

    PROFILE_NAVIGATION_CONTINUATIONS = 3
    PROFILE_NAVIGATION_LIMITATION = (
        "Coverage is incomplete: related sources named in the inspected text "
        "were not all navigated before the budget or continuation allowance ended."
    )

    def raise_read_obligation(self, error, label):
        """Request a missing read while it can still happen; degrade once it cannot.

        At finalization, tool-budget end or after the continuation allowance,
        the same request would only fail the whole run with no answer. The
        verified findings are then published with an explicit
        incomplete-coverage limitation instead.
        """
        if not self.navigation_must_degrade():
            self.run.profile_navigation_continuations += 1
            raise error
        if label not in self.run.profile_navigation_unmet:
            self.run.profile_navigation_unmet = [*self.run.profile_navigation_unmet, label]
        self.run.trace.append({"event": "read_obligation_degraded", "obligation": label, "code": error.code})

    def navigation_must_degrade(self):
        """Whether an unmet navigation obligation can no longer be requested."""
        if self.run.profile_navigation_continuations >= self.PROFILE_NAVIGATION_CONTINUATIONS:
            return True
        if self.run.finalizing:
            return True
        status = self.run.budget_status()
        return bool(status.get("finalizing")) or status.get("tool_calls_remaining", 1) <= 0

    def is_scoped_partial(self, answer):
        """Relax collection completeness for explicitly scoped, already-read findings.

        This is a wording/coverage check, not semantic support verification.
        Strict publication continues to use its separate claim verifier.
        """
        if (not has_coverage_disclosure(answer)
                or has_exhaustive_coverage_claim(coverage_claim_text(answer, self.run.scoped_grep_receipts))
                or not self.run.answer_evidence.cites_read_content(answer)):
            return False
        return not profile_scope_wording_issues(answer)

    def partial_repair_details(self, answer):
        """Bounded actionable scope diagnostics, never an admissibility receipt."""
        issues = profile_scope_wording_issues(answer)
        if not has_coverage_disclosure(answer):
            issues.insert(0, {"reason": "missing_incomplete_coverage_disclosure"})
        if has_exhaustive_coverage_claim(coverage_claim_text(answer, self.run.scoped_grep_receipts)):
            issues.insert(0, {"reason": "exhaustive_or_absence_claim"})
        if not self.run.answer_evidence.cites_read_content(answer):
            issues.insert(0, {"reason": "citation_not_opened_content"})
        return {"scope_issues": issues[:8], "coverage": "incomplete",
                "support_review": "not_assessed"}

    def is_required(self):
        """Whether the user asks for a recurring personal pattern from files."""
        recurring = re.search(
            r"\b(?:profil\w*|usual(?:ly)?|normally|routine|habits?|patterns?|"
            r"typical(?:ly)?|workflow)\b",
            self.run.question,
            re.IGNORECASE,
        )
        personal_process = (
            re.search(r"\b(?:process(?:es)?|approach(?:es)?|steps?|stages?)\b", self.run.question, re.I)
            and re.search(r"\b(?:my|i|we|our)\b", self.run.question, re.I)
        )
        return bool(recurring or personal_process)

    def read_topic_link(self, filter_terms, question_terms, normalize):
        """Opened content may link a discovery term to the asked topic."""
        from filemem.knowledge.evidence.profile_discovery import literal_topic_link
        read_ids = {
            key for record in self.run.results.values() if isinstance(record, dict)
            and not record.get("superseded")
            and record.get("tool") in {"read", "read_document", "read_documents", "read_file", "read_evidence", "grep"}
            for key in record.get("evidence_ids", [])
        }
        for item in {**self.run.lineage, **self.run.evidence}.values():
            if (item.start_line < 1 or item.end_line < item.start_line
                    or item.id not in read_ids | self.run.observation_evidence):
                continue
            if literal_topic_link(item.text, filter_terms, question_terms, normalize):
                return True
        return False

    def candidate_receipts(self):
        """Return complete candidate boundaries appropriate to the query scope."""
        generic_terms = {
            "a", "about", "all", "an", "and", "any", "approach", "are",
            "be", "case", "cases", "content", "document", "documents", "file",
            "files", "for", "from", "how", "i", "in", "information", "it",
            "my", "of", "on", "or", "pattern", "record", "records", "source",
            "the", "this", "to", "usual", "usually", "what", "when", "where",
            "which", "with", "workflow",
        }

        def terms(value):
            normalized = set()
            for term in re.findall(r"[\w-]+", str(value or "").casefold(), re.UNICODE):
                if len(term) > 5 and term.endswith("ing"):
                    term = term[:-3]
                elif len(term) > 4 and term.endswith("s"):
                    term = term[:-1]
                if term in {"revision", "revise", "revis", "edited", "editing"}:
                    term = "edit"
                if term in {"mom", "mother", "dad", "father", "parent", "parents"}:
                    term = "family"
                if term not in generic_terms:
                    normalized.add(term)
            return normalized

        question_terms = terms(self.run.question)
        receipts = []
        for receipt in self.run.coverage_receipts:
            if receipt.get("superseded"):
                continue
            filter_text = receipt.get("profile_filter_text")
            filter_terms = terms(filter_text)
            if (
                receipt.get("profile_candidate_filter")
                and filter_text
                and filter_terms
                and question_terms
                and not filter_terms.intersection(question_terms)
                and not self.read_topic_link(filter_terms, question_terms, terms)
            ):
                continue
            receipts.append(receipt)
        cross_format = bool(self.run.media_recovery.requested_family_extension_groups(self.run.question))
        duration = bool(re.search(
            r"\bhow\s+long\b|\bduration\b|\btypically\s+take\b",
            self.run.question,
            re.IGNORECASE,
        ))
        workflow = bool(re.search(
            r"\b(?:workflow|process|approach|steps?|stages?)\b",
            self.run.question,
            re.IGNORECASE,
        ))
        # Filename families discovered from top-k search are useful for
        # explicitly cross-format tasks, repeated workflow profiles and
        # timestamp duration questions. For a workflow profile, the initial
        # content hit anchors semantic relevance; the complete structural family
        # then supplies the bounded members that must be inspected.
        if cross_format or duration or workflow:
            receipts.extend(
                receipt for receipt in self.run.profile_candidate_receipts
                if not receipt.get("superseded")
            )
        return receipts

    def question_names_extension(self, extension):
        """Whether a profile question explicitly asks about this file modality."""
        extension = str(extension or "").casefold().lstrip(".")
        aliases = {
            "pdf": r"\bpdfs?\b",
            "doc": r"\b(?:docx?|word documents?)\b",
            "docx": r"\b(?:docx?|word documents?)\b",
            "ppt": r"\b(?:pptx?|powerpoint|slides?|presentations?)\b",
            "pptx": r"\b(?:pptx?|powerpoint|slides?|presentations?)\b",
            "xls": r"\b(?:xlsx?|excel|spreadsheets?|workbooks?)\b",
            "xlsx": r"\b(?:xlsx?|excel|spreadsheets?|workbooks?)\b",
            "png": r"\b(?:png|images?|photos?|pictures?)\b",
            "jpg": r"\b(?:jpe?g|images?|photos?|pictures?)\b",
            "jpeg": r"\b(?:jpe?g|images?|photos?|pictures?)\b",
            "webp": r"\b(?:webp|images?|photos?|pictures?)\b",
            "mp3": r"\b(?:mp3|audio|recordings?|voice notes?)\b",
            "wav": r"\b(?:wav|audio|recordings?|voice notes?)\b",
            "m4a": r"\b(?:m4a|audio|recordings?|voice notes?)\b",
            "mp4": r"\b(?:mp4|video|clips?)\b",
            "mkv": r"\b(?:mkv|video|clips?)\b",
            "webm": r"\b(?:webm|video|clips?)\b",
        }
        pattern = aliases.get(extension)
        return bool(pattern and re.search(pattern, self.run.question, re.IGNORECASE))
