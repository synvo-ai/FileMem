"""Advice on whether a set's filter fits a question about a recurring pattern."""

import re

from filemem.agent.service import RunService
from filemem.errors import FileMemError

_GENERIC_TERMS = {
    "a", "about", "all", "an", "and", "any", "approach", "are",
    "be", "case", "cases", "content", "document", "documents", "file",
    "files", "for", "from", "how", "i", "in", "information", "it",
    "my", "of", "on", "or", "pattern", "record", "records", "source",
    "the", "this", "to", "usual", "usually", "what", "when", "where",
    "which", "with", "workflow",
}
_SYNONYMS = {
    **dict.fromkeys(("revision", "revise", "revis", "edited", "editing"), "edit"),
    **dict.fromkeys(("mom", "mother", "dad", "father", "parent", "parents"), "family"),
}


def _topic_terms(value):
    """Words reduced to a rough stem, so that related forms compare equal."""
    terms = set()
    for term in re.findall(r"[\w-]+", str(value).casefold(), re.UNICODE):
        if len(term) > 5 and term.endswith("ing"):
            term = term[:-3]
        elif len(term) > 4 and term.endswith("s"):
            term = term[:-1]
        terms.add(_SYNONYMS.get(term, term))
    return terms


class TopicAdvice(RunService):
    """Advice on whether a set's filter fits a question about a recurring pattern.

    Whether a filter fits the question is a wording heuristic, so it may guide
    the model but not block it repeatedly: the first doubtful call is refused
    with advice and later ones run. A set that runs after the advice carries a
    notice and is never a complete profile boundary.
    """

    def _advise(self, message, code="profile_candidate_set_required", status=1):
        if not self.run.profile_scope_advised:
            self.run.profile_scope_advised = True
            raise FileMemError(
                message + " This advice is given once: a later call runs as requested, but a set "
                "with this problem does not count as a complete profile boundary.",
                code, status,
            )
        self.run.profile_scope_notice = (
            "This set ran as requested but does not count as a complete profile boundary. " + message
        )

    def check_text_filter(self, args):
        """The text filter should name the question's subject."""
        if not self.run.profile.is_required() or not args.get("text"):
            return
        filter_terms = _topic_terms(args["text"]) - _GENERIC_TERMS
        # Explicit subject names remain topic terms regardless of casing;
        # discovery hints must not erase the caller's selected predicate.
        question_terms = _topic_terms(self.run.question) - _GENERIC_TERMS
        linked_names = [
            term for term, origin in self.run.profile_navigation_candidates.items()
            if origin in self.run.profile_question_anchor_refs
        ]
        linked_words = {
            token.casefold()
            for name in linked_names
            for token in re.findall(r"[\w-]+", name, re.UNICODE)
            if len(token) >= 4
        }
        if linked_names and not filter_terms & linked_words:
            self._advise(
                "A linked person or entity was found in the question-anchor source, but this "
                "profile candidate filter does not include that relationship anchor ("
                + ", ".join(linked_names) + "). Use one linked name together with a distinctive subject term "
                "from the question, so unrelated activity is not treated as this process.",
            )
        if filter_terms and not filter_terms & question_terms and not (
                self.run.profile.read_topic_link(filter_terms, question_terms, _topic_terms)
                or self._found_matching_family()):
            self._advise(
                "This profile filter does not share a topic term with the question. "
                "Use a distinctive term from the asked subject, or first discover "
                "a relevant numbered artifact family in search, or read source text "
                "explicitly linking the chosen term to the asked topic; do not switch to "
                "an adjacent activity.",
            )

    def _found_matching_family(self):
        """Whether search found a family of files for a process or duration question."""
        found = any(
            isinstance(receipt.get("set_id"), str)
            and receipt["set_id"].startswith("artifact-family-")
            and receipt.get("member_refs")
            for receipt in self.run.profile_candidate_receipts
            if not receipt.get("superseded")
        )
        question = self.run.question
        return found and bool(
            re.search(r"\b(?:workflow|process|approach|steps?|stages?)\b", question, re.I)
            or self.run.media_recovery.requested_family_extension_groups(question)
            or re.search(r"\bhow\s+long\b|\bduration\b|\btypically\s+take\b", question, re.I)
        )

    def check_extension_only(self, args):
        """One file format by itself is not a topic."""
        if (not self.run.profile.is_required() or args.get("set_id") is not None
                or not args.get("extension") or args.get("text") or args.get("path_prefix")):
            return
        if self.run.media_recovery.requested_family_extension_groups(self.run.question):
            self._advise(
                "An extension-only set spans unrelated topics and one format is not "
                "a complete boundary for a cross-format profile. Search for shared "
                "identifiers and inspect matched files from every requested format "
                "before collecting a family set.",
                "invalid_input",
                2,
            )
        elif not self.run.profile.question_names_extension(args["extension"]):
            self._advise(
                "An extension-only set is not a topic boundary for a recurring profile: "
                "it can include unrelated files. Add distinctive content terms or scope "
                "the set to a relevant source-relative directory before collecting it.",
            )
