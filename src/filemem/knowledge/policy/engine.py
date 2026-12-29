"""Policy composition and result validation. Commits remain in the application."""

import math
from copy import deepcopy
from dataclasses import replace

from filemem.errors import FileMemError
from filemem.knowledge.policy.contracts import (
    ContextBundle,
    Evidence,
    EvidenceUnit,
    MemoryDelta,
    RetrievalTrace,
)
from filemem.knowledge.policy.policies import AssertionMemory, EvidenceContext, LexicalRetrieval
from filemem.knowledge.policy.step_context import ResultReferenceContext


def policy_error(message):
    return FileMemError(message, "policy_error", 1)


def check_query(query, limit, maximum=20):
    if (
        not isinstance(query, str)
        or not query.strip()
        or len(query) > 4000
        or type(limit) is not int
        or not 1 <= limit <= maximum
    ):
        raise FileMemError(
            f"Use a 1–4000 character query and a limit from 1 to {maximum}."
        )


class _TrackedSearch:
    """Bounded operation-local read ledger; trusted code, not a sandbox."""

    def __init__(self, services):
        self.services = services
        self.seen = {}
        self.calls = 0
        self.candidates = 0
        self.native_calls = 0
        self.native_units_seen = 0

    def lexical(self, query, limit):
        check_query(query, limit, maximum=100)
        if self.calls >= 4 or self.candidates + limit > 100:
            raise policy_error(
                "Retrieval read budget exceeded (4 calls / 100 candidates)."
            )
        self.calls += 1
        self.candidates += limit
        results = self.services.lexical(query, limit)
        if not isinstance(results, list) or len(results) > limit:
            raise policy_error("Search service exceeded its result contract.")
        for item in results:
            if not isinstance(item, Evidence):
                raise policy_error("Search service returned malformed evidence.")
            prior = self.seen.get(item.id)
            if prior is not None and replace(item, score=prior.score) != prior:
                raise policy_error(
                    "Search service changed an evidence identity during retrieval."
                )
            self.seen[item.id] = item
        return results

    def native_units(self, source_id, path=".", limit=4000):
        if (
            not isinstance(source_id, str)
            or not source_id
            or not isinstance(path, str)
            or type(limit) is not int
            or not 1 <= limit <= 100
        ):
            raise policy_error("Native-unit read requires a source, path and limit 1–100.")
        if self.native_calls >= 4 or self.native_units_seen + limit > 100:
            raise policy_error("Native-unit read budget exceeded (4 calls / 100 units).")
        self.native_calls += 1
        self.native_units_seen += limit
        results = self.services.native_units(source_id, path, limit)
        if not isinstance(results, list) or len(results) > limit:
            raise policy_error("Native-unit service exceeded its result contract.")
        if any(not isinstance(item, EvidenceUnit) for item in results):
            raise policy_error("Native-unit service returned malformed units.")
        return results


class KnowledgeEngine:
    def __init__(self, retrieval=None, memory=None, context=None, step_context=None):
        self.retrieval = retrieval or LexicalRetrieval()
        self.memory = memory or AssertionMemory()
        self.context = context or EvidenceContext()
        self.step_context = step_context or ResultReferenceContext()

    def compact_steps(self, messages, replacements):
        selected = self.step_context.select(deepcopy(messages), deepcopy(replacements))
        if (
            not isinstance(selected, (list, tuple))
            or any(type(i) is not int or i not in replacements for i in selected)
            or len(set(selected)) != len(selected)
        ):
            raise policy_error("Step context policy selected invalid observations.")
        result = deepcopy(messages)
        for index in selected:
            result[index] = deepcopy(replacements[index])
        return result, len(selected)

    @classmethod
    def from_settings(cls, settings):
        from filemem.knowledge.policy.registry import build_policies

        return cls(*build_policies(settings))

    def describe(self):
        return {
            kind: {
                "id": getattr(policy, "id", type(policy).__name__),
                "version": (
                    "1"
                    if type(policy) in (LexicalRetrieval, AssertionMemory)
                    else getattr(policy, "version", "unversioned")
                ),
            }
            for kind, policy in (
                ("retrieval", self.retrieval),
                ("memory", self.memory),
                ("context", self.context),
                ("step_context", self.step_context),
            )
        }

    def remember(self, text: str, kind: str):
        if not isinstance(text, str) or not isinstance(kind, str):
            raise FileMemError("Memory text and kind must be strings.")
        delta = self.memory.propose(text, kind)
        if (
            not isinstance(delta, MemoryDelta)
            or not isinstance(delta.text, str)
            or not delta.text.strip()
            or len(delta.text) > 4000
            or not isinstance(delta.kind, str)
            or delta.kind not in {"note", "fact", "preference"}
        ):
            raise FileMemError(
                "Memory must be 1–4000 characters with kind note, fact, or preference."
            )
        return delta

    def retrieve(self, query, limit, services):
        return list(self.retrieve_with_trace(query, limit, services).hits)

    def retrieve_with_trace(self, query, limit, services):
        check_query(query, limit)
        tracked = _TrackedSearch(services)
        results = self.retrieval.retrieve(query, limit, tracked)
        if not isinstance(results, (list, tuple)) or len(results) > limit:
            raise policy_error(
                "Retrieval policy exceeded its result budget or returned invalid hits."
            )
        ids = set()
        for item in results:
            if not isinstance(item, Evidence) or item.id in ids:
                raise policy_error(
                    "Retrieval policy returned malformed or duplicate evidence."
                )
            original = tracked.seen.get(item.id)
            if original is None or replace(item, score=original.score) != original:
                raise policy_error(
                    "Retrieval policy introduced unknown or altered evidence."
                )
            if type(item.score) not in (int, float) or not math.isfinite(item.score):
                raise policy_error("Retrieval score must be finite.")
            ids.add(item.id)
        return RetrievalTrace(
            tuple(results),
            tuple(tracked.seen.values()),
            tracked.calls,
            tracked.candidates,
        )

    def assemble_context(self, question, evidence, memories, history):
        # Prevent accidental mutation from rewriting the validation baseline.
        bundle = self.context.assemble(
            question, list(evidence), deepcopy(memories), deepcopy(history)
        )
        if not isinstance(bundle, ContextBundle):
            raise policy_error("Context policy must return a ContextBundle.")
        if (
            not isinstance(bundle.evidence, tuple)
            or any(item not in evidence for item in bundle.evidence)
            or len({item.id for item in bundle.evidence}) != len(bundle.evidence)
        ):
            raise policy_error(
                "Context policy introduced unknown or duplicate evidence."
            )
        if (
            not isinstance(bundle.memory_ids, tuple)
            or any(
                not isinstance(mid, str) or mid not in {m["id"] for m in memories}
                for mid in bundle.memory_ids
            )
            or len(set(bundle.memory_ids)) != len(bundle.memory_ids)
        ):
            raise policy_error("Context policy introduced unknown or duplicate memory.")
        if (
            not isinstance(bundle.bundle_id, str)
            or not bundle.bundle_id
            or len(bundle.bundle_id) > 64
            or type(bundle.omitted_evidence) is not int
            or bundle.omitted_evidence < 0
            or not isinstance(bundle.coverage, dict)
            or bundle.coverage.get("selected") != len(bundle.evidence)
            or bundle.coverage.get("omitted") != bundle.omitted_evidence
        ):
            raise policy_error("Context policy returned an invalid evidence bundle receipt.")
        bindings = bundle.coverage.get("bindings")
        expected_bindings = [
            {"evidence_id": item.id, "source_id": item.source_id, "locator": item.locator}
            for item in bundle.evidence
        ]
        if bindings != expected_bindings:
            raise policy_error("Context bundle bindings do not match selected evidence.")
        if not isinstance(bundle.messages, list) or not 1 <= len(bundle.messages) <= 32:
            raise policy_error("Context requires 1–32 messages.")
        for message in bundle.messages:
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or not isinstance(message["role"], str)
                or message["role"] not in {"system", "user", "assistant"}
                or not isinstance(message["content"], str)
            ):
                raise policy_error("Context policy returned malformed messages.")
        return bundle
