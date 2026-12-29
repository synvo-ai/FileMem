"""Checks that a draft did not skip a source the run already pointed to."""

import json
import re
from pathlib import Path

from filemem.agent.answers.wording.coverage import INSUFFICIENT_ANSWER, NEEDS_MORE_READING
from filemem.agent.service import RunService
from filemem.errors import FileMemError

_MAX_LISTED_FILES = 8
_MAX_PAGE_OPTIONS = 4


class ReadingChecks(RunService):
    """Checks that a draft did not skip a source the run already pointed to."""

    def check_named_source(self):
        """A file whose name matches a name in the question should be opened."""
        if self.run.question_anchor_candidate is None or self.run.question_anchor_content_read:
            return
        self.run.profile.raise_read_obligation(FileMemError(
            "A source matching a name in the user's question was found but not read. "
            "Read the exact source_id/path before answering: "
            + json.dumps(self.run.question_anchor_candidate, ensure_ascii=False),
            "content_lookup_required",
            1,
            details={"reason": "named_question_anchor_not_read"},
        ), "question_anchor")

    def check_announced_reading(self, draft):
        """A draft that says it still has to read should read, not stop."""
        if self.run.finalizing or not NEEDS_MORE_READING.search(draft.text):
            return
        candidates = self._files_to_continue(draft.citations)
        if candidates:
            raise FileMemError(
                "The draft says more source reading is needed. Continue by using read "
                "on the cited source-relative file(s), and use sequential start_line "
                "continuation when a relevant section is beyond the returned range. "
                "Do not ask the user whether to continue while an authorized read is "
                "available; if access or indexed content prevents reading, report that "
                "specific limitation. Candidates: "
                + json.dumps(candidates, ensure_ascii=False),
                "content_lookup_required",
                1,
                details={"reason": "draft_requests_more_source_reading"},
            )

    def _files_to_continue(self, citations):
        files = {}
        for item in self.run.evidence.values():
            label = self.run.labels.get(item.id)
            if (citations and label not in citations) or item.start_line < 1:
                continue
            relative = self.run._relative(item)
            if relative:
                files.setdefault((item.source_id, relative), {
                    "source_id": item.source_id,
                    "path": relative,
                    "citation": f"[{label}]" if label is not None else None,
                })
            if len(files) >= _MAX_LISTED_FILES:
                break
        return list(files.values())

    def check_pattern_sources(self, draft):
        """For recurring patterns, open the sources found for the named person."""
        if not self.run.profile.is_required():
            return
        unread = sorted(
            self.run.profile_question_anchor_refs - self.run.profile_question_anchor_read_refs)
        if unread:
            self.run.profile.raise_read_obligation(FileMemError(
                "Question-anchored search found topic-matching content for a "
                "person or entity named by the user, but that source has not "
                "been opened. Read it before describing that person's process "
                "or claiming relevant evidence is absent: " + self._with_actions(unread),
                "set_member_read_required",
                1,
            ), "question_anchor_reads")
        if not draft.is_profile_partial:
            self._check_related_names()

    def _check_related_names(self):
        """Follow at least one related name that the anchor source mentions."""
        run = self.run
        terms = {
            term for term, origin in run.profile_navigation_candidates.items()
            if origin in run.profile_question_anchor_refs
        }
        related = set().union(*(run.profile_navigation_search_refs.get(term, set()) for term in terms))
        untried = sorted(terms - run.profile_navigation_attempted_terms)
        needs_read = bool(related) and not (related & run.profile_navigation_read_refs)
        # A tried name that matched no other source leaves nothing to follow.
        needs_search = not related and bool(untried)
        if not needs_read and not needs_search:
            return
        if run.profile.navigation_must_degrade():
            # Publish the verified findings with an explicit incomplete-coverage
            # limitation instead of failing the run.
            run.profile_navigation_unmet = sorted(terms)
            return
        run.profile_navigation_continuations += 1
        if needs_read:
            raise FileMemError(
                "Question-linked search found other sources for a repeated name in the anchor text. "
                "Read at least one matching source before describing the process: "
                + self._with_actions(sorted(related)[:_MAX_LISTED_FILES]),
                "set_member_read_required",
                1,
            )
        raise FileMemError(
            "A process/profile answer has a read source that names related people or entities, "
            "but no linked source has been inspected. "
            "Search one repeated name from the question-anchor read, then read a matching source outside that anchor file: "
            + json.dumps(untried[:4], ensure_ascii=False),
            "profile_candidate_set_required",
            1,
        )

    def _with_actions(self, files):
        return json.dumps([
            {
                "source_id": source_id,
                "path": path,
                "recommended_action": self.run.media_recovery.action_for_path(path),
            }
            for source_id, path in files
        ], ensure_ascii=False)

    def check_marked_pages(self):
        """Remind once that marks on a PDF page are visible only when rendered."""
        run = self.run
        if not run.annotation_question or run.annotation_visual_reminded or run.finalizing:
            return
        pdfs = [item for item in run.evidence.values()
                if Path(item.path).suffix.casefold() == ".pdf"]
        if not pdfs or any(item.id in run.observation_evidence for item in pdfs):
            return
        run.annotation_visual_reminded = True
        raise FileMemError(
            "The question explicitly asks about a marked PDF section, but no focused "
            "rendered-page observation supports this answer yet. Use the facade `read` "
            "tool on one of these source-relative page candidates with limit=1 and a "
            "focused question about what is marked: "
            + json.dumps(self._page_options(pdfs), ensure_ascii=False)
            + ". If the relevant page is not listed, call parse_document to expose "
            "page locators, then use read with that page's start_line and question. "
            "Keep the rendered-page observation distinct from extracted source text.",
            "fidelity_escalation_required", 1,
        )

    def _page_options(self, items):
        options = {}
        for item in sorted(items, key=lambda item: (item.source_id, item.path, item.start_line, item.id)):
            match = re.match(r"^page:(\d+)(?:$|:)", str(item.locator or ""))
            page = int(match.group(1)) if match else None
            options.setdefault((item.source_id, item.path, page), {
                "source_id": item.source_id,
                "path": self.run._relative(item),
                "start_line": item.start_line,
                "page": page,
            })
            if len(options) >= _MAX_PAGE_OPTIONS:
                break
        return list(options.values())

    def check_absence_was_looked_up(self, draft, content_labels):
        """A listing or earlier answer cannot show that extracted content is absent.

        This is a narrow English guard, not a semantic verifier or a complete
        intent classifier.
        """
        if content_labels or self.run.content_lookup_completed:
            return
        subject = re.search(r"\b(transcript|transcription|audio|file|document|content)\b", draft.text, re.I)
        absence = re.search(
            r"\b(not available|unavailable|no transcript|without a transcript|"
            r"does not have|don't have|do not have|cannot (?:read|access|find)|"
            r"can't (?:read|access|find)|not indexed)\b", draft.text, re.I,
        )
        if subject and absence:
            raise FileMemError(
                "Content availability was not checked this turn. Directory listings "
                "and prior answers do not establish whether indexed text exists.",
                "content_lookup_required", 1,
            )

    def check_unseen_visuals(self, draft):
        """Offer unread visual content once when the draft says evidence is missing."""
        run = self.run
        if (run.escalation_attempted or run.fidelity_check_completed or run.finalizing
                or not INSUFFICIENT_ANSWER.search(draft.text)):
            return
        options = run.escalation.options()
        if options:
            run.fidelity_check_completed = True
            raise FileMemError(
                "Visual content you have not read yet: " + "; ".join(options) + ".",
                "fidelity_escalation_required",
                1,
            )
