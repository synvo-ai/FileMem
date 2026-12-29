"""Conservative observation-request equivalence, never semantic entailment.

Only full, closed English templates are recognized. Subjects and modifiers are
kept literally; uncertain or compound requests retain exact-only identity. The
canonical question is actually sent, not merely used as a key for another prompt.
"""
import hashlib
import re

CONTRACT = 'observation-query-equivalence:v1'

_PATTERNS = (
    ('color', r'(?:what|which) colou?r is (?P<subject>.+)\?', 'What color is {subject}?'),
    ('color', r'(?:tell me|describe) the colou?r of (?P<subject>.+)\.', 'What color is {subject}?'),
    ('text', r'what text is on (?P<subject>.+)\?', 'What text is on {subject}?'),
    ('text', r'read the text on (?P<subject>.+)\.', 'What text is on {subject}?'),
    ('count', r'how many (?P<subject>.+) are visible\?', 'How many {subject} are visible?'),
    ('count', r'count the visible (?P<subject>.+)\.', 'How many {subject} are visible?'),
)
_UNSAFE = frozenset('and or not no without except unless than before after if it its this that these those they their there here same other any all every each'.split())


def query_dependency(question):
    """Bind caller wording and the actual effective producer query separately."""
    if not isinstance(question, str):
        return None
    effective, family = question, None
    # Whitespace/case normalization only participates in the recognized grammar;
    # unrecognized prompts keep their original bytes, punctuation and casing.
    normalized = ' '.join(question.split())
    for kind, pattern, template in _PATTERNS:
        match = re.fullmatch(pattern, normalized, re.IGNORECASE)
        if not match:
            continue
        subject = match['subject']
        tokens = subject.split()
        if (not 1 <= len(tokens) <= 8 or any(t.casefold() in _UNSAFE for t in tokens)
                or not re.fullmatch(r'[A-Za-z][A-Za-z -]*', subject)):
            break
        # Keep subject casing and every modifier: proper-name case is not
        # assumed irrelevant. No article deletion, stemming or synonym matching.
        effective, family = template.format(subject=subject), kind
        break
    return {'contract': CONTRACT, 'requested_query': question,
            'effective_query': effective, 'requirement_family': family,
            'requested_sha256': hashlib.sha256(question.encode()).hexdigest(),
            'effective_sha256': hashlib.sha256(effective.encode()).hexdigest(),
            'reuse_scope': 'compatible_requirement' if family else 'exact_only',
            'semantic_support': 'not_verified'}
