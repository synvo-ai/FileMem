import hashlib
import json

from filemem.knowledge.policy.contracts import ContextBundle, MemoryDelta
from filemem.prompts import content as prompt_content


class LexicalRetrieval:
    id = "baseline.lexical"

    def retrieve(self, query, limit, services):
        return services.lexical(query, limit)


class AssertionMemory:
    id = "baseline.assertion"

    def propose(self, text, kind):
        return MemoryDelta(text.strip(), kind)


class EvidenceContext:
    id = "baseline.evidence_budget"
    version = "2"

    def __init__(self, evidence_chars=18000):
        self.evidence_chars = evidence_chars

    def assemble(self, question, evidence, memories, history):
        selected = []
        remaining = self.evidence_chars
        for item in evidence:
            if len(item.text) <= remaining:
                selected.append(item)
                remaining -= len(item.text)
        # The model receives a bounded projection, but every projected row keeps
        # an opaque evidence id and its source/locus binding.  This lets the
        # claim gate replay the exact raw registry item after compaction without
        # leaking filesystem paths into the prompt.
        records = [
            {
                "citation": f"[{i}]",
                "evidence_id": e.id,
                "source_id": e.source_id,
                "locator": e.locator,
                "text": e.text,
            }
            for i, e in enumerate(selected, 1)
        ]
        # Paths are displayed locally, not sent to a model.
        system = prompt_content("grounding")
        # Stable instructions/history first; variable current-turn context last.
        # Do not put source content, timestamps, or a changing question in the prefix.
        messages = [{"role": "system", "content": system}]
        for message in history:
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] not in {"user", "assistant"}
                or not isinstance(message["content"], str)
            ):
                from filemem.errors import FileMemError

                raise FileMemError(
                    "History must contain user/assistant text messages only.",
                    "policy_error",
                    1,
                )
            messages.append(dict(message))
        payload = {
            "evidence": records,
            "owner_memories": [
                {"kind": m["kind"], "text": m["text"]} for m in memories
            ],
            "question": question,
        }
        messages.append(
            {
                "role": "user",
                "content": (
                    json.dumps(payload, ensure_ascii=False)
                    if records or memories
                    else question
                ),
            }
        )
        bundle_id = hashlib.sha256(json.dumps(
            {"question": question, "evidence": [item.id for item in selected],
             "omitted": len(evidence) - len(selected)},
            sort_keys=True,
        ).encode()).hexdigest()[:24]
        return ContextBundle(
            messages,
            tuple(selected),
            tuple(m["id"] for m in memories),
            bundle_id,
            len(evidence) - len(selected),
            {
                "selected": len(selected),
                "omitted": len(evidence) - len(selected),
                "complete": len(evidence) == len(selected),
                "bindings": [
                    {"evidence_id": e.id, "source_id": e.source_id, "locator": e.locator}
                    for e in selected
                ],
            },
        )


class DiverseLexicalRetrieval:
    """Round-robin documents within a larger BM25 pool; no model calls."""

    id = "baseline.lexical_diverse"
    version = "1"

    def __init__(self, candidate_limit=40):
        self.candidate_limit = candidate_limit

    def retrieve(self, query, limit, services):
        groups = {}
        for hit in services.lexical(query, max(limit, self.candidate_limit)):
            groups.setdefault(hit.document_id, []).append(hit)
        selected = []
        while groups and len(selected) < limit:
            for document in list(groups):
                selected.append(groups[document].pop(0))
                if not groups[document]:
                    del groups[document]
                if len(selected) == limit:
                    break
        return selected
