"""Source-only excerpts for synthesis, not semantic memory or support verdicts."""

import json
import re

from filemem.knowledge.evidence.observations import _quote_key
from filemem.knowledge.evidence.query_preview import _source_structure


def _quote_span(text, quote):
    """Locate normalized literal text while retaining original source offsets."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote)
    tokens, positions, offset = [], [], 0
    for match in re.finditer(r'\S+', text):
        token = _quote_key(match[0])
        tokens.append(token)
        positions.append((offset, offset + len(token), match.start(), match.end()))
        offset += len(token) + 1
    normalized = ' '.join(tokens)
    key = _quote_key(quote)
    start = normalized.find(key)
    if start < 0:
        return None
    hits = [p for p in positions if p[1] > start and p[0] < start + len(key)]
    return (hits[0][2], hits[-1][3]) if hits else None


def _excerpt(text, span, allowance):
    """Copy a raw slice without manufacturing truncated words or quantities."""
    if not text or allowance <= 0:
        return 0, 0
    begin, end = span or (0, 0)
    if end - begin > allowance:
        begin = end = 0  # requested span stays explicitly unrepresented
    left = max(0, begin - min(160, allowance - (end - begin)))
    for token in re.finditer(r'\S+', text):
        if token.start() < left < token.end():
            left = token.end()
            break
    right = min(len(text), left + allowance)
    for token in re.finditer(r'\S+', text):
        if token.start() < right < token.end():
            right = token.start()
            break
    # An oversized non-whitespace unit can include emoji followed by a valid
    # quote. Keep that whole literal only at safe word/quantity boundaries;
    # never manufacture a suffix such as345 from12345.
    def boundary(position):
        if position in (0, len(text)):
            return True
        def protected(char):
            return char.isalnum() or char in '_$€£¥.,%+-:/@'
        return not (protected(text[position - 1]) and protected(text[position]))
    if (span and not (left <= begin and end <= right) and end - begin <= allowance
            and boundary(begin) and boundary(end)):
        return begin, end
    return left, max(left, right)


def packet(question, rows, preferred=(), quotes=(), max_bytes=24000, *, needs=()):
    """Select delivered source slices by bound needs, never by a support verdict.

    Needs are navigation only. A bound quote cannot borrow another source's text;
    unmet or oversized requests stay unrepresented. Legacy unbound quotes retain
    their earlier navigation meaning. Existing 12-row/1200-char/packet caps apply.
    """
    words = set(re.findall(r'\w{3,}', question.casefold()))
    priority = set(preferred)
    requests = [dict(n) for n in needs[:24]]
    requests.extend({'labels': [], 'quote': q, 'text': ''} for q in quotes[:24])
    selected, anchors = [], {}
    for need in requests:
        labels = set(need.get('labels') or ())
        terms = set(re.findall(r'\w{3,}', str(need.get('text') or '').casefold()))
        candidates = []
        for index, row in enumerate(rows):
            if labels and row['label'] not in labels:
                continue
            span = _quote_span(row['text'], need.get('quote'))
            overlap = sum(word in row['text'].casefold() for word in terms)
            if not labels and not span and not overlap:
                continue
            candidates.append((bool(span), overlap, row['label'] in priority, -index, index, span))
        if candidates:
            *_, index, span = max(candidates, key=lambda c: c[:4])
            if index not in selected:
                selected.append(index)
                anchors[index] = span
    ranked = sorted(range(len(rows)), key=lambda i: (
        rows[i]['label'] in priority,
        sum(word in rows[i]['text'].casefold() for word in words), i), reverse=True)
    selected.extend(i for i in ranked if i not in selected)
    result = {'evidence': [], 'omitted_count': len(rows),
              'selection_policy': 'source-bound-needs-v1',
              'navigation_needs_not_represented': len(requests),
              'scope': 'Previously delivered source excerpts only; incomplete selection, not task coverage or support approval.'}
    included_units = set()
    for index in selected:
        if len(result['evidence']) >= 12:
            break
        row = rows[index]
        text = row['text']
        identity_fields = ('source_id', 'path', 'source_version', 'locus')
        identity = ((tuple(row[k] for k in identity_fields), text, tuple(row.get('certifies', ())))
                    if all(row.get(k) for k in identity_fields) else ('row', index))
        if identity in included_units:
            continue
        span = anchors.get(index)
        if span is None:
            span = next((_quote_span(text, q) for q in quotes if _quote_span(text, q)), None)
        if span is None:
            match = next((m for m in re.finditer(r'\w{3,}', text) if m[0].casefold() in words), None)
            span = (match.start(), match.end()) if match else None
        reserve = min(1200, span[1] - span[0]) if span else 0
        structure, structural_chars = [], 0
        for fragment in _source_structure(text):
            if structural_chars + len(fragment['text']) <= 1200 - reserve:
                structure.append(fragment)
                structural_chars += len(fragment['text'])
        left, right = _excerpt(text, span, 1200 - structural_chars)
        item = {**row, **({'structure_spans': structure, 'structure_is_partial': True} if structure else {}),
                'text': text[left:right], 'excerpt_start': left, 'excerpt_end': right,
                'excerpted': right - left != len(text)}
        proposed = {**result, 'evidence': [*result['evidence'], item], 'omitted_count': result['omitted_count'] - 1}
        if len(json.dumps(proposed, ensure_ascii=False).encode()) <= max_bytes:
            result = proposed
            included_units.add(identity)
    result['navigation_needs_not_represented'] = sum(not any(
        (not n.get('labels') or row['label'] in n['labels'])
        and (not n.get('quote') or _quote_span(row['text'], n['quote']))
        and (n.get('quote') or n.get('labels') or any(
            word in row['text'].casefold() for word in re.findall(r'\w{3,}', str(n.get('text') or '').casefold())))
        for row in result['evidence']) for n in requests)
    return result
