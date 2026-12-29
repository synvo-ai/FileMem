"""Literal, bounded navigation previews for already-selected source evidence.

This is not a relevance score or a support check. It only makes the location of
query words visible without changing the source unit used for citation.
"""

import re
import json


_TOKEN = re.compile(r"\w+", re.UNICODE)
_EXCERPT_UNIT = re.compile(r"[^\s<>]+", re.UNICODE)
_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "my", "of", "on",
    "or", "the", "to", "was", "were", "what", "when", "where", "which",
    "who", "with", "you", "your",
})


def lexical_candidate_map(lineage, selected, path_for, *, limit=24):
    """Project unselected lexical candidates to bounded, path-only navigation."""
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("Candidate-map limit must be from 1 to 64.")
    selected_documents = {
        (item.source_id, item.document_id)
        for item in selected
    }
    candidates = {}
    for rank, item in enumerate(lineage, 1):
        key = (item.source_id, item.document_id)
        if key in selected_documents or key in candidates:
            continue
        path = path_for(item)
        if not isinstance(path, str) or not path:
            continue
        candidates[key] = {
            "source_id": item.source_id,
            "path": path,
            "pool_rank": rank,
        }
    rows = list(candidates.values())
    return {
        "scope": "unselected_documents_in_bounded_lexical_pool",
        "coverage_status": "partial",
        "navigation_only": True,
        "candidates": rows[:limit],
        "omitted_observed_candidates": max(0, len(rows) - limit),
        "coverage": (
            "Paths from the observed bounded lexical candidate pool only. This is not a source "
            "inventory or evidence of file contents; omission does not establish absence. "
            "Read a candidate before making content claims."
        ),
    }


def _bounded_excerpt(source_text, begin, end, max_chars):
    """Copy a bounded window without cutting contiguous words or quantities.

    Markup delimiters separate units so compact tables do not become one huge
    token. Oversize units can be omitted; the full source remains behind its ref.
    """
    left = max(0, begin - max(0, (max_chars - (end - begin)) // 2))
    right = min(len(source_text), left + max_chars)
    left = max(0, right - max_chars)
    for unit in _EXCERPT_UNIT.finditer(source_text):
        if unit.start() < left < unit.end():
            left = unit.start() if end - unit.start() <= max_chars else unit.end()
            break
    right = min(len(source_text), left + max_chars)
    for unit in _EXCERPT_UNIT.finditer(source_text):
        if unit.start() < right < unit.end():
            right = unit.start()
            break
    if left > begin or right < end or right <= left:
        return None
    excerpt = source_text[left:right].strip()
    if not excerpt:
        return None
    return ("…" if left else "") + excerpt + ("…" if right < len(source_text) else "")


def literal_query_preview(query: str, source_text: str, *, max_chars: int = 180) -> dict | None:
    """Return the strongest contiguous query-token match and its source span.

    Prefer the number of non-stopword tokens, then total phrase length. A
    single token must contain at least four characters to avoid weak matches.
    The preview is copied from source text; it is not a model summary.
    """
    query_tokens = [match.group().casefold() for match in _TOKEN.finditer(query)][:32]
    source_tokens = list(_TOKEN.finditer(source_text))
    if not query_tokens or not source_tokens:
        return None
    source_words = [match.group().casefold() for match in source_tokens]
    candidates = {}
    for width in range(1, min(4, len(query_tokens)) + 1):
        for start in range(len(query_tokens) - width + 1):
            phrase = tuple(query_tokens[start:start + width])
            content_count = sum(word not in _STOP and len(word) >= 3 for word in phrase)
            if not content_count or (width == 1 and len(phrase[0]) < 4):
                continue
            candidates[phrase] = max(candidates.get(phrase, 0), content_count)
    best = None
    for width in range(1, min(4, len(source_words)) + 1):
        for start in range(len(source_words) - width + 1):
            phrase = tuple(source_words[start:start + width])
            content_count = candidates.get(phrase)
            if content_count is None:
                continue
            rank = (content_count, width, -start)
            if best is None or rank > best[0]:
                best = (rank, start, width)
    if best is None:
        return None
    (content_count, width, _), start, _ = best
    end = source_tokens[start + width - 1].end()
    begin = source_tokens[start].start()
    excerpt = _bounded_excerpt(source_text, begin, end, max_chars)
    if excerpt is None:
        return None
    return {
        "matched_phrase": source_text[begin:end],
        "matched_content_tokens": content_count,
        "matched_query_tokens": width,
        "excerpt": excerpt,
    }


def literal_match_candidates(query: str, evidence: list[dict], *, limit: int = 8) -> list[dict]:
    """One bounded navigation preview per path from an existing ranked hit set."""
    by_source_path = {}
    for rank, item in enumerate(evidence, 1):
        path = item.get("path")
        if not isinstance(path, str) or not path:
            continue
        key = (item.get("source_id"), path)
        match = literal_query_preview(query, str(item.get("text") or ""))
        candidate = {
            "path": path,
            "source_id": item.get("source_id"),
            "first_hit_rank": rank,
            "literal_match": match,
        }
        prior = by_source_path.get(key)
        score = (
            (match or {}).get("matched_content_tokens", 0),
            (match or {}).get("matched_query_tokens", 0),
        )
        if prior is None:
            by_source_path[key] = candidate
        else:
            candidate["first_hit_rank"] = prior["first_hit_rank"]
            old = prior["literal_match"] or {}
            if score > (
                old.get("matched_content_tokens", 0),
                old.get("matched_query_tokens", 0),
            ):
                by_source_path[key] = candidate
    return sorted(
        by_source_path.values(),
        key=lambda item: (
            -(item["literal_match"] or {}).get("matched_content_tokens", 0),
            -(item["literal_match"] or {}).get("matched_query_tokens", 0),
            item["first_hit_rank"],
        ),
    )[:limit]


def _source_structure(source):
    """Copy generic source headings/field keys; never infer a schema or a fact."""
    headings, fields = [], []
    offset = 0
    seen = set()
    for line in source.splitlines(keepends=True):
        text = line.strip()
        candidate = None
        heading = bool(text and len(text) <= 100 and (
            re.match(r"^#{1,6}\s+", text) or
            (any(c.isalpha() for c in text) and text.upper() == text)))
        if heading:
            candidate = text
        elif re.match(r"^[\w /()-]{2,48}:", text):
            candidate = text.split(":", 1)[0] + ":"
        if candidate and candidate not in seen:
            seen.add(candidate)
            if len(candidate) > 40:
                candidate = candidate[:40].rsplit(" ", 1)[0]
            if candidate:
                begin = source.find(candidate, offset, offset + len(line))
                if begin >= 0:
                    (headings if heading else fields).append(
                        {"text": candidate, "start": begin, "end": begin + len(candidate)})
        offset += len(line)
    selected = headings[-1:] + fields[:1] + (fields[-1:] if len(fields) > 1 else [])
    return selected[:3]


def compact_source_spans(
    query: str, evidence: list[dict], versions: dict[str, str], *, limit: int = 3,
) -> list[dict]:
    """Keep bounded verbatim support with current labels when a result compacts.

    This retains selected source text, not a claim summary. The original result
    remains available by ref, and a span never implies whole-file coverage.
    """
    ranked = []
    seen = set()
    for rank, item in enumerate(evidence):
        evidence_id = item.get("evidence_id")
        citation = item.get("citation")
        if (item.get("kind") != "file_content"
                or not isinstance(evidence_id, str) or evidence_id in seen
                or not isinstance(citation, str) or not citation):
            continue
        seen.add(evidence_id)
        source_text = item.get("text")
        if not isinstance(source_text, str) or not source_text.strip():
            continue
        structure = _source_structure(source_text)
        allowance = 240 - sum(len(item["text"]) for item in structure)
        match = literal_query_preview(query, source_text, max_chars=allowance)
        excerpt = (match or {}).get("excerpt") or _bounded_excerpt(source_text, 0, 0, allowance)
        if excerpt is None:
            continue
        span = {
            "evidence_id": evidence_id,
            "citation": citation,
            "source_id": item.get("source_id"),
            "path": item.get("path"),
            "version": versions.get(evidence_id),
            "locus": item.get("locus"),
            "excerpt": excerpt,
            **({"structure_spans": structure, "structure_is_partial": True} if structure else {}),
        }
        ranked.append((
            -(match or {}).get("matched_content_tokens", 0),
            -(match or {}).get("matched_query_tokens", 0),
            rank,
            span,
        ))
    ranked.sort(key=lambda row: row[:3])
    return [row[3] for row in ranked[:limit]]


def compact_audio_observations(
    query: str, evidence: list[dict], versions: dict[str, str],
) -> list[dict]:
    """Retain bounded audio wording separately from source-verbatim support.

    Callers supply canonical, already delivered units. Existing certification
    is copied, never inferred from the transcript or its producer name.
    """
    ranked = []
    seen = set()
    for rank, item in enumerate(evidence):
        evidence_id = item.get('evidence_id')
        observation = item.get('observation')
        text = item.get('text')
        if (item.get('kind') != 'audio_observation' or item.get('citable') is not True
                or not isinstance(evidence_id, str) or evidence_id in seen
                or not versions.get(evidence_id)
                or not isinstance(item.get('citation'), str) or not item['citation']
                or not isinstance(observation, dict)
                or not isinstance(text, str) or not text.strip()):
            continue
        seen.add(evidence_id)
        match = literal_query_preview(query, text, max_chars=240)
        excerpt = (match or {}).get('excerpt') or _bounded_excerpt(text, 0, 0, 240)
        if excerpt is None:
            continue
        span = {key: item.get(key) for key in (
            'evidence_id', 'citation', 'source_id', 'path', 'kind', 'locus', 'certifies',
        )}
        span.update({
            'version': versions[evidence_id], 'observation': dict(observation),
            'excerpt': excerpt, 'source_verbatim': False,
        })
        ranked.append((-(match or {}).get('matched_content_tokens', 0),
                       -(match or {}).get('matched_query_tokens', 0), rank, span))
    ranked.sort(key=lambda row: row[:3])
    spans = []
    for row in ranked:
        if len(json.dumps([*spans, row[3]], ensure_ascii=False).encode()) <= 4096:
            spans.append(row[3])
        if len(spans) == 3:
            break
    return spans


def compact_document_reads(query, documents, versions):
    """Keep bounded per-file continuity, never generated cross-file conclusions."""
    previews = []
    second_spans = []
    for document in documents[:12]:
        if not isinstance(document, dict):
            continue
        status = document.get("document_status")
        status = status if isinstance(status, dict) else {}
        rows = document.get("evidence")
        rows = rows if isinstance(rows, list) else []
        rows = [row for row in rows if isinstance(row, dict)
                and row.get("evidence_id") in versions]
        spans = compact_source_spans(query, rows, versions, limit=2)
        preview = {
            "preview_is_partial": True,
            "document_status": {key: status[key] for key in
                                ("source_id", "path", "state", "level", "reason")
                                if key in status},
            "source_support_spans": spans[:1],
            "omitted_evidence_units": max(0, len(rows) - len(spans[:1])),
        }
        for key in ("start_line", "limit", "next_start_line", "continuation", "truncated"):
            if key in document:
                preview[key] = document[key]
        for key in ("warnings", "notices"):
            values = document.get(key)
            if isinstance(values, list) and values:
                preview[key] = [str(value)[:160] for value in values[:2]]
                preview["omitted_" + key] = max(0, len(values) - 2)
        if len(json.dumps([*previews, preview], ensure_ascii=False).encode()) <= 12000:
            previews.append(preview)
            if len(spans) > 1:
                second_spans.append((preview, spans[1]))
    # Give every fitting document its first span before spending the shared
    # budget on a second span. Later units may contain a qualification or
    # contradiction, but selection remains lexical, not a support judgment.
    for preview, span in second_spans:
        preview["source_support_spans"].append(span)
        preview["omitted_evidence_units"] -= 1
        if len(json.dumps(previews, ensure_ascii=False).encode()) > 12000:
            preview["source_support_spans"].pop()
            preview["omitted_evidence_units"] += 1
    return {
        "documents": previews,
        "omitted_documents": max(0, len(documents) - len(previews)),
        "notice": (
            "Bounded excerpts and per-file navigation from the delivered read batch; "
            "not complete file coverage, verified claims or a cross-file summary. "
            "Reopen the result_ref for omitted text."
        ),
    }


def catalog_path_probe(token: str) -> str:
    """Conservative plural prefix for bounded literal path discovery only.

    The exact query is retained separately. No corpus terms or model calls;
    metadata matches remain navigation rather than content evidence.
    """
    if not (token.isascii() and token.isalpha() and token.islower() and len(token) >= 6):
        return token
    if token.endswith("ies"):
        prefix = token[:-3]
        return prefix if len(prefix) >= 4 else token
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token
