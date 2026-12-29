"""Wording checks for coverage limits, abstentions and exhaustive claims.

These are narrow English heuristics, never a verdict on factual support.
"""

import re

SET_CONTENT_FIELDS = frozenset({
    "numeric_values", "email_values", "date_values", "summary", "start", "end",
    "entity_values", "label_values", "native_fields", "presentation_fields",
    "spreadsheet_values", "spreadsheet_rows", "audio_regions", "video_tracks",
})
# Narrow English guard for answers that give up on missing information; not a
# semantic classifier.
INSUFFICIENT_ANSWER = re.compile(
    r"\b(?:not (?:mentioned|found|specified|stated|provided|included|listed|shown|"
    r"available|present|explicit(?:ly)?)|does(?:n't| not) (?:specify|mention|contain|"
    r"include|provide|state|show|list)|do(?:n't| not) (?:specify|mention|contain|"
    r"include|provide|state|show|list)|no (?:information|mention|data|details|record)|"
    r"(?:cannot|can't|unable to) (?:determine|find|answer|confirm|identify|locate)|"
    r"insufficient|(?:is|are) missing)\b",
    re.I,
)
NEEDS_MORE_READING = re.compile(
    r"\b(?:not fully (?:visible|shown|available)\s+(?:in|from)\s+(?:the\s+)?"
    r"(?:initial|first|provided)\s+(?:pages?|excerpt|results?)|"
    r"need(?:s)? to read (?:further|more|the rest)|"
    r"(?:continue|keep) reading (?:further|more|the rest)?|"
    r"would you like me to continue reading|"
    r"(?:initial|first) search (?:only )?returned (?:the )?(?:initial|first) page)\b",
    re.I,
)
BOUNDED_ABSTENTION = re.compile(
    r"\b(?:insufficient|not enough|cannot verify|could not verify|"
    r"unable to verify|not documented|not established|cannot determine|"
    r"could not determine|no citable evidence)\b",
    re.I,
)


def is_bounded_abstention(text):
    """Whether an answer explicitly reports an unresolved evidence gap."""
    return bool(BOUNDED_ABSTENTION.search(text or ""))


def has_coverage_disclosure(text):
    """Require an explicit partial-coverage statement when a boundary cannot page."""
    return bool(re.search(
        r"\b(?:coverage\s+(?:is\s+)?(?:incomplete|partial)|"
        r"not\s+all\s+(?:files|documents|candidates|records)\s+"
        r"(?:were\s+)?(?:inspected|read|verified|checked)|"
        r"could\s+not\s+(?:inspect|read|verify|extract)\s+all|"
        r"(?:incomplete|partial|limited)\s+(?:source\s+|document\s+)?coverage)\b",
        text or "",
        re.I,
    ))


def has_exhaustive_coverage_claim(text):
    """Detect broad claims that cannot follow from a content-incomplete set."""
    text = text or ""
    # Limitations about an inspected subset are not claims about the corpus.
    # Remove these constructions before looking for positive exhaustive claims;
    # otherwise phrases such as "cannot certify this is an exhaustive list"
    # and "none of the documents I inspected" are false positives.
    text = re.sub(
        r"\b(?:cannot|can't|could not|couldn't|do not|don't|not able to)\s+"
        r"(?:certify|claim|assert|establish|say|confirm|rule out)\b"
        r"[^.!?\n]{0,120}?\b(?:exhaustive|complete|only|all|absence|no other)\b",
        " ",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\bnone\s+of\s+the\s+(?:documents|files|records|candidates|matches)\s+"
        r"(?:i|we)\s+(?:inspected|read|checked|reviewed)\b",
        " ",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b(?:not|isn't|is\s+not|never|no)\b[^.!?\n]{0,80}?"
        r"\b(?:a\s+)?(?:confirmed\s+)?(?:exhaustive|complete)\b",
        " ",
        text,
        flags=re.I,
    )
    return bool(re.search(
        r"\b(?:all\s+(?:the\s+)?(?:[\w&.-]+\s+){0,10}"
        r"(?:files|documents|candidates|companies|records|appearances|industries)|"
        r"every\s+(?:file|document|candidate|company|record)|none\s+of\s+the|"
        r"no\s+(?:matching\s+)?(?:files|documents|candidates|companies|records|matches)\b|"
        r"only\s+(?:the\s+)?matching\s+(?:files|documents|candidates|companies|records|matches)\b|"
        r"only\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
        r"(?:matching\s+)?(?:files?|documents?|papers?|records?|matches)\b|"
        r"\b(?:matches|results|documents|files|papers|records)\b[^.!?\n]{0,60}\bonly\b|"
        r"nothing\s+(?:was|is)\s+(?:found|present)|there\s+are\s+no\b|"
        r"no\s+other\s+(?:files|documents|candidates|companies|records)|"
        r"(?:completed|complete)\s+(?:the\s+)?(?:bounded\s+)?(?:coverage|candidate[- ]set|"
        r"search|scan|review|investigation)\b|"
        r"\b(?:candidate[- ]set|coverage|search|scan|review|investigation)\b"
        r"[^.!?\n]{0,80}\bcomplete\b|"
        r"complete\s+(?:list|set|coverage)|exhaustive\s+(?:scan|search|read|list|coverage|review)|"
        r"in\s+total)\b",
        text,
        re.I,
    ))


def coverage_claim_text(text, scoped_grep_receipts):
    """Exclude only receipt-bound, single-file indexed-text negatives."""
    checked = text or ""
    for receipt in scoped_grep_receipts:
        path = receipt.get("path")
        pattern = receipt.get("pattern")
        if not isinstance(path, str) or not isinstance(pattern, str) or not pattern:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", checked)
        updated = []
        for sentence in sentences:
            path_is_scoped = bool(re.search(
                rf"(?<![\w./-]){re.escape(path)}(?![\w./-])",
                sentence,
            ))
            if (
                path_is_scoped
                and pattern.casefold() in sentence.casefold()
                and re.search(r"\bindexed\s+(?:extracted\s+)?text\b", sentence, re.I)
            ):
                # Leave any independent corpus-wide wording in the sentence
                # intact; replace only the local negative phrase.
                sentence = re.sub(
                    r"\bno\s+(?:matching\s+)?matches\b",
                    "zero literal matches",
                    sentence,
                    count=1,
                    flags=re.I,
                )
            updated.append(sentence)
        checked = " ".join(updated)
    return checked


def classify_coverage(payload, *, boundary=None):
    """Normalize controller coverage into the two-state public contract."""
    if boundary is None:
        boundary = payload
    complete = bool(payload.get("complete", boundary.get("exhaustive")))
    text_coverage = payload.get("text_coverage")
    if isinstance(text_coverage, dict):
        complete = complete and text_coverage.get("status") == "complete"
    reduction = payload.get("reduction")
    if isinstance(reduction, dict) and reduction.get("field") == "label_values":
        complete = complete and bool(reduction.get("complete"))
    return (
        "complete"
        if complete
        and bool(boundary.get("exhaustive"))
        and payload.get("next_offset") is None
        else "partial"
    )


def has_complete_content_projection(receipt):
    """Metadata-set exhaustion alone must not force a content-answer synthesis."""
    if not isinstance(receipt, dict) or receipt.get("complete") is not True:
        return False
    if receipt.get("content_complete") is not True:
        return False
    fields = receipt.get("fields")
    return isinstance(fields, list) and bool(SET_CONTENT_FIELDS.intersection(fields))
