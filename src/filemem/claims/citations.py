"""Shared citation grammar. Labels validate identity, never factual entailment."""

import re

from filemem.errors import FileMemError

# Machine-readable repair reasons.
CITATION_UNKNOWN_LABEL = "citation_unknown_label"
CITATION_MISSING_REQUIRED = "citation_missing_required"


def citation_labels(answer):
    # Code and explicitly double-quoted literal references are not citations.
    prose = re.sub(r"```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)", "", answer)
    prose = re.sub(r"(`+).*?\1", "", prose, flags=re.DOTALL)
    prose = re.sub(r'"[^"\n]*"|“[^”\n]*”', "", prose)
    # Legal reports conventionally put the publication year in square
    # brackets (for example ``[2024] EWHC 24``).  That bracket is not a
    # FileMem evidence label.  Mask only the year when a report abbreviation
    # and report number follow, leaving ordinary numeric citations untouched.
    prose = re.sub(
        r"\[(?:19|20)\d{2}\](?=\s+(?:\d+\s+)?[A-Z][\w()./&-]*(?:\s+[A-Z][\w()./&-]*)*\s+\d+)",
        "",
        prose,
    )
    prose = re.sub(
        r"(?i)(\b(?:at|para|paras|paragraph|paragraphs)\s+)\[\d+\]",
        r"\1",
        prose,
    )
    labels = set()
    for match in re.finditer(r"(?<![\w\\])\[(\d+(?:\s*,\s*\d+)*)\]", prose):
        for value in match.group(1).split(","):
            value = value.strip()
            if len(value) > 9:
                raise FileMemError("Citation label is too long.", "invalid_citations", 1)
            labels.add(int(value))
    return labels


def citation_problem(answer, available, required):
    """Return ``(reason, unknown_labels)`` without raising; ``reason`` is None when valid."""
    cited = citation_labels(answer)
    available = set(available)
    unknown = cited - available
    if unknown:
        return CITATION_UNKNOWN_LABEL, unknown
    if required and not cited:
        return CITATION_MISSING_REQUIRED, set()
    return None, set()


def validate_citations(answer, available, required):
    reason, unknown = citation_problem(answer, available, required)
    if reason is not None:
        raise FileMemError(
            "Model returned missing or unknown citations; answer withheld. "
            "Available labels: "
            + ", ".join(str(n) for n in sorted(set(available)))
            + ". Reason: "
            + reason
            + (". Unknown labels: " + ", ".join(str(n) for n in sorted(unknown)) if unknown else "")
            + ".",
            "invalid_citations",
            1,
            details={
                "reason": reason,
                "unknown_labels": sorted(unknown),
                "available_labels": sorted(set(available)),
                "required": bool(required),
            },
        )
    return citation_labels(answer)
