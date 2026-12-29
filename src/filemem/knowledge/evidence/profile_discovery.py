"""Literal discovery links from opened source text, never support receipts."""

import re


_RELATION = re.compile(
    r"\b(?i:boss|mentor|colleague|friend|client|meeting with|met with|"
    r"talk(?:ed)? to|email(?:ed)? to|ask(?:ed)?|discussed with|"
    r"spoke with|spoke to|catch[- ]?up with)[ \t]+"
    r"([A-Z][a-z]{2,}(?:[ \t]+[A-Z][a-z]{2,})?)"
)
_HEADINGS = {"profile", "summary", "overview", "introduction", "background",
             "notes", "details", "appendix", "contents", "conclusion"}


def relationship_names(text):
    """A following heading/new line is not a person's name."""
    return [match[1].strip() for match in _RELATION.finditer(text)
            if match[1].split()[0].casefold() not in _HEADINGS]


def literal_topic_link(text, filter_terms, question_terms, normalize):
    """Require the discovery term and asked topic in the same short clause.

    This licenses a lexical candidate boundary only. It is neither semantic
    relevance, complete question coverage nor support for a generated answer.
    """
    if not filter_terms or not question_terms:
        return False
    for clause in re.split(r"[.!?\n]+", text):
        if len(clause) > 1200:
            continue
        tokens = normalize(clause)
        if filter_terms <= tokens and question_terms.intersection(tokens):
            return True
    return False
