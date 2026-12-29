"""Scope wording checks for answers about recurring personal patterns."""

import re

PROFILE_SOURCE_SCOPE = re.compile(
    r"\b(?:(?:inspected|read|observed|reviewed|examined|cited)\s+"
    r"(?:documents|sources|records|notes|examples|files|evidence)|"
    r"(?:documents|sources|records|notes|examples|files|evidence)\s+"
    r"(?:that\s+)?(?:I|we)\s+(?:have\s+)?(?:inspected|read|observed|reviewed|examined))\b",
    re.I,
)
PROFILE_RECURRENCE = re.compile(
    r"\b(?:usual(?:ly)?|normally|always|typical(?:ly)?|routine|habits?|patterns?|workflows?)\b", re.I,
)


def profile_scope_wording_issues(answer):
    """Recognize local source scope, including explicitly scoped Markdown sections.

    Section scope ends at the next heading; a colon lead applies only to its
    paragraph/list. A general disclaimer never scopes a separate habit claim.
    This is still a wording check, not a factual-support verdict.
    """
    prose = re.sub(r"`[^`\n]*\.[A-Za-z0-9]{1,8}`", "source file", answer)
    prose = prose.replace("**", "").replace("__", "")
    issues = []
    if not PROFILE_SOURCE_SCOPE.search(prose):
        issues.append({"reason": "missing_inspected_source_scope"})
    section_scope = lead_scope = False
    for line in prose.splitlines():
        heading = re.match(r"^\s*#{1,6}\s+(.+)$", line)
        if heading:
            section_scope = bool(PROFILE_SOURCE_SCOPE.search(heading[1]))
            lead_scope = False
            # A short noun heading names a topic; it does not assert a habit.
            if re.fullmatch(r"(?:[0-9]+[.)]?\s*)?(?:my\s+)?(?:usual\s+|typical\s+)?"
                            r"(?:workflow|routine|habit|pattern)s?\s*:?", heading[1], re.I):
                continue
        if not line.strip():
            lead_scope = False
            continue
        if PROFILE_SOURCE_SCOPE.search(line) and line.rstrip().endswith(":"):
            lead_scope = True
        for sentence in re.split(r"[.!?]+", line):
            if (PROFILE_RECURRENCE.search(sentence)
                    and not PROFILE_SOURCE_SCOPE.search(sentence)
                    and not section_scope and not lead_scope):
                issues.append({"reason": "unscoped_recurrence", "excerpt": sentence.strip()[:240]})
    return issues[:8]
