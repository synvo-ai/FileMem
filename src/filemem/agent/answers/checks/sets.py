"""Checks for answers that describe a whole set of files."""

import json
import re

from filemem.agent.planning import task_control
from filemem.agent.answers.wording.coverage import (
    has_complete_content_projection,
    has_exhaustive_coverage_claim,
)
from filemem.agent.answers.set_receipts import is_complete, list_files, member_files
from filemem.agent.evidence.ledger import is_content
from filemem.agent.service import RunService
from filemem.errors import FileMemError

_DIGEST_EXCERPT_CHARS = 420


def _is_dated_directory(receipt):
    """A projection of date values over one explicit directory."""
    return bool(receipt.get("path_prefix")) and "date_values" in receipt.get("fields", [])


class SetChecks(RunService):
    """Checks for answers that describe a whole set of files."""

    def can_still_read(self, files):
        """Whether the tool budget allows reading every one of these files."""
        remaining = max(0, self.run.settings["harness.max_tool_calls"] - self.run.tool_calls)
        return not self.run.coverage_budget_exhausted and len(files) <= remaining

    def check_abstention(self, has_partial_profile_set):
        """Do not abstain when the content of a complete set was already returned.

        A complete projection of another set must not turn an incomplete
        pattern question into a retry, and catalog metadata alone is no reason
        to expect an answer.
        """
        if not has_partial_profile_set and any(
                has_complete_content_projection(item) for item in self.run.coverage_receipts):
            raise FileMemError(
                "Evidence coverage is complete; synthesize the answer from the returned evidence "
                "or state a specific, evidenced limitation.",
                "synthesis_required",
                1,
            )

    def check_pages(self, draft):
        """Finish a paged set, or say that its coverage is incomplete."""
        if not self.run.plan.is_required():
            return
        incomplete = self._incomplete_receipts()
        if not incomplete or draft.is_profile_partial:
            return
        receipt, exhausted = incomplete[-1], self.run.coverage_budget_exhausted
        has_next_page = type(receipt.get("next_offset")) is int and not exhausted
        if not has_next_page and not draft.overstates_coverage:
            return
        if has_next_page:
            advice = "Continue only this persisted set using its next offset."
        elif exhausted:
            advice = (
                "The selected-evidence budget is exhausted; do not request another page. "
                "Answer only with verified partial findings, explicitly say coverage is "
                "incomplete, and make no exhaustive or absence claim."
            )
        else:
            advice = (
                "No further page is available; answer only with verified partial findings, "
                "explicitly say coverage is incomplete, and make no exhaustive or absence claim."
            )
        raise FileMemError(
            "An exhaustive/profile answer cannot be finalized while a set is "
            "paged or incomplete. " + advice + " Required boundary: "
            f"set_id={receipt.get('set_id')}, offset="
            f"{receipt.get('next_offset') if has_next_page else None}, "
            f"limit={receipt.get('limit')}, fields={receipt.get('fields')}, "
            f"labels={receipt.get('labels')}.",
            "set_coverage_required",
            1,
        )

    def _incomplete_receipts(self):
        receipts = self.run.coverage_receipts
        incomplete = [
            receipt for receipt in receipts
            if not receipt.get("superseded")
            and (not is_complete(receipt) or receipt.get("content_complete") is False)
        ]
        if any(receipt.get("complete") is True and _is_dated_directory(receipt) for receipt in receipts):
            # An earlier broad, exploratory projection does not invalidate a
            # later explicit directory. Its own unfinished pages still count.
            incomplete = [receipt for receipt in incomplete if _is_dated_directory(receipt)]
        return incomplete

    def check_exhaustive_answer(self, draft):
        """Back "all matching files" with members that were read and cited."""
        if not self.run.plan.is_required() or draft.is_profile_partial:
            return
        is_lookup = bool(task_control.COLLECTION_LOOKUP.search(self.run.question))
        text_sets = [
            receipt for receipt in self.run.coverage_receipts
            if not receipt.get("superseded")
            and receipt.get("coverage_status") == "complete"
            and isinstance(receipt.get("text_coverage"), dict)
            and receipt["text_coverage"].get("status") == "complete"
            and isinstance(receipt.get("scope_filters"), dict)
            and receipt["scope_filters"].get("text")
        ]
        asks_for_all = is_lookup or has_exhaustive_coverage_claim(self.run.question)
        if not (draft.claims_everything
                or (asks_for_all and not draft.discloses_gaps)
                or (is_lookup and text_sets)):
            return
        if is_lookup:
            self._check_lookup(draft, text_sets)
        self._check_dated_directories()

    def _check_lookup(self, draft, text_sets):
        """Check the answer to "which documents match this content condition"."""
        if not text_sets:
            if draft.overstates_coverage:
                raise FileMemError(
                    "This question asks which documents match a content condition. "
                    "Top-k search cannot establish the complete list. Use analyze_set "
                    "with a focused text filter and check both catalog and text coverage; "
                    "if the corpus cannot be covered, state that coverage is incomplete "
                    "and give only the verified matches.",
                    "set_coverage_required",
                    1,
                )
            return
        members = set().union(*(member_files(receipt) for receipt in text_sets))
        unread = sorted(members - self.run.ledger.inspected_files())
        if unread:
            if self.can_still_read(unread):
                raise FileMemError(
                    "The complete text-filtered candidate set has unread matching "
                    "documents. Read each matching source before giving a complete list: "
                    + list_files(unread),
                    "set_member_read_required",
                    1,
                )
            if draft.overstates_coverage:
                raise FileMemError(
                    "The matching set is complete, but not every matching document "
                    "could be read within the available budget. Report only supported "
                    "matches and explicitly say coverage is incomplete.",
                    "set_coverage_required",
                    1,
                )
            return
        if draft.discloses_gaps:
            raise FileMemError(
                "The complete text-filtered candidate set was read. Synthesize "
                "the complete list from those source-backed findings instead of "
                "reporting incomplete coverage.",
                "synthesis_required",
                1,
            )
        uncited = sorted(members - self.run.ledger.cited_files(draft.citations))
        if uncited:
            raise FileMemError(
                "A complete list answer must cite at least one opened content "
                "unit from every matching document. Missing source citations: "
                + list_files(uncited),
                "invalid_citations",
                1,
            )

    def _check_dated_directories(self):
        """Read every member of a completed date projection, then synthesize once."""
        receipts = self._finished_dated_directories()
        inspected = self.run.ledger.inspected_files()
        for receipt in receipts:
            missing = [
                path for path in receipt["member_paths"]
                if (receipt.get("source_id"), path) not in inspected
            ]
            if missing:
                raise FileMemError(
                    "An exhaustive date-filter answer needs content reads for every "
                    "member in the completed directory projection. Read each missing "
                    "source-relative path with limit=1 before finalizing: "
                    + json.dumps(missing[:64], ensure_ascii=False),
                    "set_member_read_required",
                    1,
                )
        if receipts and not self.run.set_synthesis_repair_used:
            self.run.set_synthesis_repair_used = True
            raise FileMemError(
                "All members in the completed date projections now have live content "
                "evidence. Re-synthesize the exhaustive answer from this compact "
                "source digest, include every matching member, and cite the evidence "
                "labels shown. Do not infer dates from metadata or claim a count beyond "
                "the listed evidence.\n" + self._digest(receipts),
                "set_synthesis_required",
                1,
            )

    def _finished_dated_directories(self):
        """Completed date projections; a child directory replaces its parent."""
        receipts = [
            receipt for receipt in self.run.coverage_receipts
            if receipt.get("complete") is True and receipt.get("content_complete") is True
            and _is_dated_directory(receipt) and receipt.get("member_paths")
        ]
        prefixes = {str(receipt["path_prefix"]) for receipt in receipts}

        def has_child(receipt):
            parent = str(receipt["path_prefix"])
            return any(prefix != parent and prefix.startswith(parent.rstrip("/") + "/") for prefix in prefixes)

        return [receipt for receipt in receipts if not has_child(receipt)]

    def _digest(self, receipts):
        """One labelled excerpt per member, in set order."""
        first_content = {}
        for item in self.run.evidence.values():
            if is_content(item):
                first_content.setdefault((item.source_id, self.run._relative(item)), item)
        members = dict.fromkeys(
            (receipt.get("source_id"), path)
            for receipt in receipts for path in receipt["member_paths"]
        )
        lines = []
        for member in members:
            item = first_content.get(member)
            if item is not None:
                excerpt = re.sub(r"\s+", " ", item.text).strip()[:_DIGEST_EXCERPT_CHARS]
                lines.append(f"[{self.run.labels[item.id]}] {member[1]}: {excerpt}")
        return "\n".join(lines)
