"""Deterministic, authority-free diagnostics for the strict claim gate.

Nothing here admits, rewrites or certifies a claim. Trace records are
content-free (codes, counts, lengths, short hashes). Correction hints are
navigation text for the model: they may quote bounded spans of the cited
observation, are only rendered into an existing correction prompt, are never
stored in results or traces, and any resubmission passes the normal gates.
"""
import hashlib
import re
from functools import lru_cache
from collections import Counter
from decimal import Decimal, InvalidOperation

from filemem.knowledge.evidence.observations import _quote_key

MAX_TRACE_RECORDS = 12
MAX_REASON_CODES = 4
MAX_SPAN_CHARACTERS = 300
MAX_SCAN_CHARACTERS = 200_000
MAX_HINTS = 8
MAX_HINT_BYTES = 4000
MIN_OVERLAP = 0.5
# Gap codes whose claim still publishes its exact source observation.
EXCERPT_GAPS = frozenset({"submitted_assertion_not_verified", "unverified_observations",
                          "semantic_scope_unverified"})
_NUMBER = re.compile(r"(?<!\w)-?\d+(?:,\d{3})*(?:\.\d+)?(?!\w)")
_DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b")


def short_hash(value):
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:8]


def locus_key(value):
    """Shape-normalize a locator; only equivalent spellings compare equal."""
    text = re.sub(r"\s+", "", str(value)).casefold().replace("–", "-").replace("—", "-")
    match = re.fullmatch(r"(?:lines?|ln|l)[:=]?([0-9]+)(?:-([0-9]+))?", text)
    if match:
        return f"lines:{match[1]}-{match[2] or match[1]}"
    match = re.fullmatch(r"([0-9]+)-([0-9]+)", text)
    if match:
        return f"lines:{match[1]}-{match[2]}"
    match = re.fullmatch(r"(?:page|pg|p)\.?[:=]?([0-9]+)", text)
    if match:
        return f"page:{match[1]}"
    return text


@lru_cache(maxsize=32)
def _token_spans(text):
    """Tokenize once per distinct text; a ledger often fails several claims on one item."""
    return tuple((m.group().casefold(), m.start(), m.end()) for m in re.finditer(r"\w+", text))


def nearest_span(quote, items):
    """Best exact span by token overlap across cited items, or None.

    Returns ``(item_index, span)``. Pure and deterministic; the span is a
    verbatim slice of the observation text, bounded in length.
    """
    wanted = [m.group().casefold() for m in re.finditer(r"\w+", quote)]
    if not wanted:
        return None
    size = len(wanted)
    target = Counter(wanted)
    best = None  # (score, -item_index, item_index, start, end)
    for item_index, item in enumerate(items):
        spans = _token_spans(item.text[:MAX_SCAN_CHARACTERS])
        if not spans:
            continue
        window = Counter()
        overlap = 0
        width = min(size, len(spans))
        for position, (token, _, _) in enumerate(spans):
            if target[token] > window[token]:
                overlap += 1
            window[token] += 1
            if position >= width:
                old = spans[position - width][0]
                window[old] -= 1
                if target[old] > window[old]:
                    overlap -= 1
            if position >= width - 1:
                score = overlap / size
                if best is None or (score, -item_index) > (best[0], best[1]):
                    first = position - width + 1
                    best = (score, -item_index, item_index, spans[first][1], spans[position][2])
    if best is None or best[0] < MIN_OVERLAP:
        return None
    _, _, item_index, start, end = best
    span = items[item_index].text[start:end]
    return item_index, " ".join(span.split())[:MAX_SPAN_CHARACTERS]


def _decimals(values):
    result = set()
    for value in values:
        try:
            result.add(Decimal(value.replace(",", "")))
        except InvalidOperation:
            pass
    return result


def _present(pattern, items, limit=15):
    seen = []
    for item in items:
        for value in pattern.findall(item.text[:MAX_SCAN_CHARACTERS]):
            if value not in seen:
                seen.append(value[:30])
                if len(seen) >= limit:
                    return seen
    return seen


def correction_hint(claim, reason, labels):
    """Navigation hint for a literal/quote that is absent from the cited items."""
    items = claim.get("items", [])
    refs = ", ".join(f"[{label}]" for label in labels)
    if reason in {"quote_not_found", "deterministic_support_unavailable",
                  "representation_or_quote_not_certified"}:
        quote = claim.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            return None
        if any(_quote_key(quote) in _quote_key(item.text) for item in items):
            return None
        found = nearest_span(quote, items)
        body = ("no close span in the cited item(s)" if found is None else
                f"nearest exact span in [{labels[found[0]] if found[0] < len(labels) else '?'}]: "
                + repr(found[1]))
        return f"quote not found verbatim in cited {refs}; {body}. Copy an exact span or omit the claim."
    if reason == "unsupported_numeric_literal":
        values = _NUMBER.findall(claim["text"])
        observed = _decimals(v for item in items for v in _NUMBER.findall(item.text))
        missing = [v for v in dict.fromkeys(values) if not _decimals([v]) <= observed]
        if not missing:
            return None
        return (f"number(s) {', '.join(missing[:6])} not in cited {refs}; numbers present: "
                f"{', '.join(_present(_NUMBER, items)) or 'none'}. Computed values need a certificate.")
    if reason == "unsupported_date_literal":
        observed = " ".join(item.text for item in items)
        missing = [v for v in dict.fromkeys(_DATE.findall(claim["text"])) if v not in observed]
        if not missing:
            return None
        return (f"date(s) {', '.join(missing[:6])} not in cited {refs}; dates present: "
                f"{', '.join(_present(_DATE, items)) or 'none'}.")
    if reason == "unsupported_quoted_literal":
        observed = " ".join(item.text for item in items).casefold()
        missing = [v for v in re.findall(r'["“]([^"”\n]{2,200})["”]', claim["text"])
                   if " ".join(v.split()).casefold() not in observed]
        if not missing:
            return None
        found = nearest_span(missing[0], items)
        body = ("no close span" if found is None else
                f"nearest exact span in [{labels[found[0]] if found[0] < len(labels) else '?'}]: "
                + repr(found[1]))
        return f"quoted phrase not found in cited {refs}; {body}."
    return None


def claim_record(claim, index, gap_reasons, result):
    """Content-free per-claim record: codes, lengths, short hash and booleans."""
    assessment = claim.get("assessment") or {}
    quote = claim.get("quote") if isinstance(claim.get("quote"), str) else None
    text = claim.get("submitted_text", claim.get("text"))
    record = {
        "claim_index": index, "claim_type": claim.get("claim_type"),
        "assessment_status": assessment.get("status"),
        "reasons": [str(r)[:60] for r in (assessment.get("reasons") or [])[:MAX_REASON_CODES]],
        "text_equals_quote": (None if quote is None or not isinstance(text, str)
                              else _quote_key(text) == _quote_key(quote)),
        "quote_characters": None if quote is None else len(quote),
        "quote_sha8": None if quote is None else short_hash(_quote_key(quote)),
        "quote_in_cited_observation": (None if quote is None else any(
            _quote_key(quote) in _quote_key(item.text) for item in claim.get("items", []))),
        "evidence_count": len(claim.get("evidence", [])),
    }
    codes = list(dict.fromkeys(gap_reasons))
    if not codes and result.get("status") == "insufficient":
        codes = [str(result.get("reason"))[:60]]
    if not codes:
        status = "admitted"
    elif all(code in EXCERPT_GAPS for code in codes):
        status = "excerpt"
    else:
        status = "dropped"
    record["final_status"] = status
    record["gap_code"] = codes[0][:60] if codes else None
    return record
