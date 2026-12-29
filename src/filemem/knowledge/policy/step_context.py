"""Replaceable, deterministic oldest-first selection of tool observations."""

import json


class ResultReferenceContext:
    """Compact oldest stored results once the request passes a character limit.

    The limit counts serialized message characters, not tokens. Compaction
    stops at three quarters of the limit (200,000 -> 150,000 by default)."""
    id = "baseline.result_references"
    version = "3"

    def __init__(self, limit=200000):
        self.limit = limit
        self.target = limit * 3 // 4

    def select(self, messages, replacements):
        size = len(json.dumps(messages, ensure_ascii=False))
        if size <= self.limit:
            return []
        selected = []
        for index, replacement in sorted(replacements.items()):
            saving = len(json.dumps(messages[index], ensure_ascii=False)) - len(
                json.dumps(replacement, ensure_ascii=False)
            )
            if saving <= 0:
                continue
            selected.append(index)
            size -= saving
            if size <= self.target:
                break
        return selected


def compact_claim_feedback(messages, records):
    """Project superseded application feedback only, keeping native pairs intact.

    Records are application-owned exact message identities, not content markers.
    No source, question, result or lineage is removed from authoritative storage.
    """
    import hashlib

    projected = list(messages)
    for pair in records[:-1]:
        for entry in pair:
            index = entry['index']
            if type(index) is not int or not 2 <= index < len(messages):
                continue
            message = messages[index]
            if message.get('role') not in {'assistant', 'user'} or message.get('tool_calls'):
                continue
            identity = hashlib.sha256(json.dumps(message, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if identity != entry['sha256']:
                continue
            projected[index] = {**message, 'content': (
                'Superseded unvalidated claim draft.' if message['role'] == 'assistant' else
                'Superseded application claim assessment; use the latest assessment. '
                'Source results and live lineage remain retained; no task completion is implied.')}
    return projected
