"""Metadata probes derived from a query for catalog discovery."""

import re

from filemem.knowledge.evidence.query_preview import catalog_path_probe

CATALOG_DATE_WORDS = frozenset({
    "jan", "january", "feb", "february", "mar", "march", "apr", "april",
    "may", "jun", "june", "jul", "july", "aug", "august", "sep",
    "sept", "september", "oct", "october", "nov", "november", "dec",
    "december", "mon", "monday", "tue", "tues", "tuesday", "wed",
    "weds", "wednesday", "thu", "thur", "thurs", "thursday", "fri",
    "friday", "sat", "saturday", "sun", "sunday",
})


def catalog_informative_terms(value):
    return [
        token for token in re.findall(r"[\w-]+", str(value or ""), re.UNICODE)
        if (len(token) >= 4
            and token.casefold() not in CATALOG_DATE_WORDS
            and not re.fullmatch(r"\d+(?:[-/]\d+)*", token))
    ]


def catalog_discovery_queries(query, anchors, *, limit=3):
    """Build metadata probes without turning date fragments into broad scans.

    `search_catalog` matches substrings in fields such as timestamps and file
    sizes. Bare day/year tokens therefore make poor automatic discovery terms;
    retain a complete query, then use its informative words and anchors.
    """
    probes = []

    def add(value):
        value = " ".join(str(value or "").split()).strip()[:200]
        if value and value.casefold() not in {item.casefold() for item in probes}:
            probes.append(value)

    raw_query = " ".join(str(query or "").split()).strip()[:200]
    query_terms = catalog_informative_terms(raw_query)
    if query_terms or re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", raw_query):
        add(raw_query)
    if query_terms:
        add(" ".join(query_terms))
    for term in query_terms:
        add(catalog_path_probe(term))
    for anchor in anchors:
        terms = catalog_informative_terms(anchor)
        if terms:
            add(" ".join(terms))
    return probes[:max(1, min(8, limit))]


def catalog_discovery_terms(query, anchors):
    """Terms safe to use when ranking metadata-only candidates by path."""
    return list(dict.fromkeys(
        token.casefold()
        for value in (query, *anchors)
        for token in catalog_informative_terms(value)
    ))
