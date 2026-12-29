"""Patterns for currency arithmetic stated in an answer."""

import re

CURRENCY_MULTIPLICATION = re.compile(
    r"(?:(?P<count>\d+)\s*(?:×|x|\*)\s*\*{0,2}"
    r"(?:US\$|S\$|\$|USD\s*|SGD\s*)(?P<unit_amount>\d[\d,]*(?:\.\d{1,2})?)\*{0,2}|"
    r"\*{0,2}(?:US\$|S\$|\$|USD\s*|SGD\s*)"
    r"(?P<unit_amount_reversed>\d[\d,]*(?:\.\d{1,2})?)\*{0,2}"
    r"\s*(?:×|x|\*)\s*(?P<count_reversed>\d+))\s*=\s*\*{0,2}"
    r"(?:US\$|S\$|\$|USD\s*|SGD\s*)(?P<total>\d[\d,]*(?:\.\d{1,2})?)\*{0,2}",
    re.I,
)
ENUMERATED_NAMED_SUBJECTS = re.compile(
    r"\b(?P<items>[A-Z][A-Z0-9]{1,}"
    r"(?:\s*,\s*[A-Z][A-Z0-9]{1,})*"
    r"\s+(?:and|&)\s+[A-Z][A-Z0-9]{1,})"
    r"(?:\s+Part\s+[A-Z0-9]+)?\s+(?:modules?|exams?|subjects?)\b"
)
UNIT_FEE_CONTEXT = re.compile(
    r"\b(?:per\s+(?:module|exam|subject)|(?:1|one)\s+"
    r"(?:module|exam|subject)|retak\w*\s+(?:1|one)\s+"
    r"(?:module|exam|subject))\b",
    re.I,
)


def enumerated_subject_count(question):
    """Count explicit named exam/module subjects in a question's list."""
    for match in ENUMERATED_NAMED_SUBJECTS.finditer(str(question or "")):
        items = re.split(r"\s*(?:,|\band\b|&)\s*", match.group("items"), flags=re.I)
        items = [item.strip().casefold() for item in items if item.strip()]
        if len(items) >= 2 and len(set(items)) == len(items):
            return len(items), items
    return None, []
