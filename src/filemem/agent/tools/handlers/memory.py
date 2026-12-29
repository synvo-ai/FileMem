"""Tools that use earlier observations, owner memories, skills and stored results."""

import json
import re

from filemem.agent.service import RunService
from filemem.claims.ledger import canonical_evidence
from filemem.errors import FileMemError
from filemem.knowledge.evidence.observations import assess
from filemem.core.skills import MAX_TOTAL_LOADED_BYTES


class MemoryHandlers(RunService):
    """Tools that use earlier observations, owner memories, skills and stored results."""

    def load_skill(self, request):
        try:
            skill_args = json.loads(request.call.arguments)
        except (TypeError, json.JSONDecodeError) as exc:
            raise FileMemError(
                "load_skill arguments must be a JSON object.", "invalid_tool", 2
            ) from exc
        if (not isinstance(skill_args, dict)
                or set(skill_args) != {"skill_id"}
                or not isinstance(skill_args["skill_id"], str)):
            raise FileMemError(
                "load_skill requires one enabled skill_id.", "invalid_tool", 2
            )
        skill_id = skill_args["skill_id"]
        if skill_id in self.run.loaded_skills:
            result = {"skill_id": skill_id, "already_loaded": True}
        else:
            skill = self.run.skills.load(skill_id)
            skill_bytes = len(skill["content"].encode("utf-8"))
            if self.run.loaded_skill_bytes + skill_bytes > MAX_TOTAL_LOADED_BYTES:
                raise FileMemError(
                    "The per-run skill context allowance is exhausted.",
                    "budget_exhausted", 1,
                )
            self.run.loaded_skills.add(skill_id)
            self.run.loaded_skill_bytes += skill_bytes
            result = {
                "skill_id": skill_id,
                "loaded": True,
                "injected_before_next_model_turn": True,
                "authority": "guidance_only; application permissions and budgets still apply",
            }
        return result

    def recall_observations(self, request):
        args = request.args
        items = self.run.app.observation_memory.recall(**args)
        self.run.ledger.record(items)
        self.run.ledger.select(items)
        return {"evidence": [self.run.ledger.wire_evidence(e) for e in items],
                  "coverage": "Bounded recall of previously observed indexed chunks only; empty results do not establish absence."}

    def read_result(self, request):
        args = request.args
        return self.run.tool_results.read(
            args.get("ref"), args.get("cursor"), args.get("limit", 4000)
        )

    def read_evidence(self, request):
        args = request.args
        item = self.run.evidence.get(args["evidence_id"])
        if item is None:
            raise FileMemError(
                "Evidence ID is not available in this turn. Use search, grep, ls or read_file first.",
                "invalid_tool",
                2,
            )
        if item.id not in self.run.filesystem_evidence:
            self.run.app._validate_evidence(item)
        return self.run.ledger.wire_evidence(item)

    def certify(self, request):
        args = request.args
        available = {self.run.labels[e.id]: e for e in self.run.evidence.values()}
        if not set(args["labels"]) <= set(available):
            raise FileMemError("Certification requires current evidence labels.", "invalid_tool", 2)
        items = [canonical_evidence(self.run, available[label]) for label in args["labels"]]
        result = assess(args["claim_type"], items, args.get("quote"))
        result["evidence"] = [self.run.ledger.wire_evidence(e) for e in items]
        result["next_action"] = ("Inspect the exact locus under existing grants; unsupported representations remain unmet."
                                 if result["status"] == "unmet" else "Submit a structured claim; publication independently verifies semantic support.")
        return result

    def lookup_memory(self, request):
        """Return owner memories; aggregate questions get one exact-match lookup."""
        args = request.args
        if self.run.aggregate_question:
            return self._lookup_for_aggregate(args)
        # Even an empty lookup result reveals memory-derived information.
        self.run.used_memory = True
        terms = re.findall(r"\w+", args["query"].casefold())[:32]
        matches = [
            m
            for m in self.run.app.memories()
            if any(term in m["text"].casefold() for term in terms)
        ]
        selected, size = [], 0
        for memory in matches[: args["limit"]]:
            if size + len(memory["text"]) > 12000:
                break
            selected.append({k: memory[k] for k in ("id", "text", "kind")})
            size += len(memory["text"])
        return {
            "memories": selected,
            "kind": "owner_assertions",
            "omitted": len(matches) - len(selected),
        }

    def _lookup_for_aggregate(self, args):
        if self.run.aggregate_memory_calls >= 1:
            raise FileMemError(
                "Aggregate memory lookup already completed; use the current "
                "candidate evidence and answer the bounded count.",
                "aggregate_search_budget",
                1,
            )
        self.run.aggregate_memory_calls += 1
        self.run.used_memory = True
        terms = re.findall(r"\w+", args["query"].casefold())[:32]
        matches = [
            m for m in self.run.app.memories()
            if all(term in m["text"].casefold() for term in terms)
        ]
        return {"memories": matches[: args["limit"]], "kind": "owner_assertions"}
