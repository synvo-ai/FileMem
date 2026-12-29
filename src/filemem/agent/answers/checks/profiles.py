"""Checks for answers about a recurring personal pattern.

Such an answer describes a population, so it needs a complete set of candidate
files for the topic, or it must limit itself openly to the files inspected.
"""

import json

from filemem.agent.answers.set_receipts import (
    is_complete,
    is_complete_profile_set,
    is_profile_boundary,
    list_files,
    member_files,
)
from filemem.agent.service import RunService
from filemem.errors import FileMemError


class ProfileChecks(RunService):
    """Checks for answers about a recurring personal pattern."""

    def _has_complete_set(self):
        return any(is_complete_profile_set(item) for item in self.run.profile.candidate_receipts())

    def has_partial_set(self):
        return any(
            is_profile_boundary(item) and not is_complete(item)
            for item in self.run.profile.candidate_receipts()
        )

    def check_abstention(self, draft):
        """An abstention still needs a real look for the pattern, or an honest scope."""
        if not self.run.profile.is_required() or self._has_complete_set():
            return
        if not self.has_partial_set():
            raise FileMemError(
                "A recurring-profile or duration answer needs a complete, non-empty, "
                "topic-filtered candidate set before publication. Use analyze_set "
                "with distinctive content terms or a relevant path-prefix; an "
                "extension alone can span unrelated topics. Inspect the returned "
                "members before summarizing. A top-k search or empty set is not "
                "evidence that the pattern or records are absent.",
                "profile_candidate_set_required",
                1,
            )
        if not draft.discloses_gaps:
            raise FileMemError(
                "The profile candidate boundary is incomplete. Publish only an "
                "insufficient-evidence outcome that explicitly says coverage is "
                "incomplete; do not make a profile-wide conclusion.",
                "set_coverage_required",
                1,
            )

    def check_candidate_set(self, draft):
        """Require a complete topic set before any statement about the pattern."""
        if not self.run.profile.is_required() or draft.is_profile_partial or self._has_complete_set():
            return
        if self.run.answer_evidence.cites_read_content(draft.text):
            raise FileMemError(
                "The inspected content can support partial observations, but not a "
                "complete profile. Rewrite from that content, explicitly say "
                "'Coverage is incomplete.', identify the inspected sources with "
                "current citations, and scope findings to those inspected documents. "
                "Do not infer a usual pattern, exact total or absence across unread sources.",
                "profile_partial_scope_required", 1,
                details=self.run.profile.partial_repair_details(draft.text),
            )
        raise FileMemError(
            "A recurring-profile answer cannot be published from top-k search or "
            "an ungrounded absence claim. First build a complete, non-empty, "
            "topic-filtered candidate set with analyze_set, then inspect its "
            "relevant members and cite their content.",
            "profile_candidate_set_required",
            1,
        )

    def check_members(self, draft):
        """Keep citations inside the candidate set and its members inspected."""
        if not self.run.profile.is_required() or draft.is_profile_partial:
            return
        members = set().union(*(
            member_files(receipt) for receipt in self.run.profile.candidate_receipts()
            if not receipt.get("superseded") and is_complete_profile_set(receipt)
        ))
        if not members:
            raise FileMemError(
                "A recurring-profile or duration answer needs a complete, non-empty, "
                "filtered candidate set before publication. Use analyze_set with a "
                "focused content, path-prefix, or extension boundary, then inspect "
                "the relevant members. A top-k search or empty set is not evidence "
                "that the pattern or records are absent.",
                "profile_candidate_set_required",
                1,
            )
        self._check_citations_in_set(draft, members)
        self._check_members_inspected(draft, members)

    def _check_citations_in_set(self, draft, members):
        """The set is the declared support scope of the answer.

        Hits from other searches must not silently support a supposedly complete
        profile. The source read for a name in the question is the exception: it
        defines the relationship that was followed to build the set.
        """
        run = self.run
        read = run.profile_question_anchor_read_refs
        outside = run.ledger.cited_files(draft.citations) - members - (
            run.profile_question_anchor_refs & read)
        unread_hits = sorted((outside & run.profile_search_refs) - read)
        if unread_hits:
            raise FileMemError(
                "A question-matching search result is cited outside the complete "
                "profile set but has not been opened. Read the specific source "
                "before using it as supplemental evidence: " + list_files(unread_hits[:16]),
                "set_member_read_required",
                1,
            )
        supplemental = outside & run.profile_search_refs & read
        if supplemental and draft.overstates_coverage:
            raise FileMemError(
                "This profile answer uses directly searched and read sources "
                "outside its complete filtered candidate set. Keep those citations "
                "as supplemental observations, explicitly say 'Coverage is "
                "incomplete.', and do not make an exhaustive or every-occurrence "
                "claim. Expand the focused candidate boundary when a complete "
                "profile depends on them.",
                "profile_supplemental_coverage_required",
                1,
                details=run.profile.partial_repair_details(draft.text),
            )
        unrelated = sorted(outside - supplemental)
        if unrelated:
            raise FileMemError(
                "This profile answer cites source content outside its complete, "
                "filtered candidate boundary. Do not use these top-k or adjacent "
                "sources to support the profile. If a source is directly relevant, "
                "add it through a focused analyze_set boundary, inspect the complete "
                "result, and then synthesize from that boundary. Out-of-boundary "
                "citations: " + list_files(unrelated[:32]),
                "invalid_citations",
                1,
            )

    def _check_members_inspected(self, draft, members):
        missing = sorted(members - self.run.ledger.inspected_files())
        if not missing:
            return
        if self.run.set_checks.can_still_read(missing):
            raise FileMemError(
                "A complete profile candidate set has unread members. Read or "
                "promote each missing source before summarizing a usual pattern: "
                + json.dumps([
                    {
                        "source_id": source_id,
                        "path": path,
                        "recommended_action": self.run.media_recovery.action_for_path(path),
                    }
                    for source_id, path in missing
                ], ensure_ascii=False),
                "set_member_read_required",
                1,
            )
        if draft.overstates_coverage:
            raise FileMemError(
                "The complete indexed candidate boundary has members that could "
                "not be inspected within this run's remaining budget. Give only "
                "supported partial findings, say 'Coverage is incomplete.', and "
                "do not characterize them as the user's usual or exhaustive pattern. "
                "Unread members: " + list_files(missing[:64]),
                "set_coverage_required",
                1,
            )
