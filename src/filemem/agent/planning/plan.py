"""The task plan: requirements, obligations and what is still open."""

import copy
import json
import re

from filemem.agent.planning import task_control
from filemem.agent.messages import legacy_surface
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.harness.contracts import ToolCall
from filemem.knowledge.calibration.certification import CLAIM_TYPES
from filemem.claims.types import importance, scope_fields
from filemem.agent.planning.plan_demands import bind_plan, bind_requirements, requirement_items, scope_text
from filemem.prompts import content as prompt_content

_MAX_PLAN_CALLS = 4
_MAX_OBLIGATIONS = 12
# Changing one of these makes it a different obligation.
_IDENTITY_FIELDS = (
    "claim", "claim_type", "route", "scope", "set_id", "evidence_scope", "requirement_ids",
)
_CLAIM_TYPE_GUIDANCE = {
    "META": "Source metadata only. Document structure/wording is content, not filesystem metadata.",
    "REFERENT": "Entity identity only, not a general summary or personal habit.",
    "AGGREGATE": "Application-backed set/count/filter/reduce/group result. A scoped qualitative synthesis is not an arithmetic aggregate; use the actual certified content representation without asserting universal frequency or coverage.",
}


class TaskPlan(RunService):
    """The task plan: requirements, obligations and what is still open."""

    def finish_planning_incomplete(self):
        """Close exhausted planning, never its unmet requirement or evidence gap."""
        self.run.planning_followup_required = False
        self.run.planning_followup_reason = None
        self.run.task_state["plan_requested"] = True
        self.run.task_state["planning_incomplete"] = True
        self.run.plan_missing_requirements = max(1, self.run.plan_missing_requirements)
        self.run.trace.append({"event": "planning_incomplete_finalization", "model_step": self.run.calls})

    def task_review_prompt(self, answer):
        if not self.run.obligations:
            return prompt_content("planning")
        detail = json.dumps(self.run.pending_obligations(answer), ensure_ascii=True)[:12000]
        return self.run.obligations_prompt + " Unresolved work-record data: " + detail

    def update(self, args):
        self.run.tracing.event("plan", "started", "plan")
        try:
            result = self._update(args)
        except BaseException as exc:
            self.run.tracing.event("plan", "failed", "plan", reason_codes=[getattr(exc, "code", "other")])
            raise
        self.run.tracing.event("plan", "partial" if result.get("budget_exhausted") else "completed", "plan",
                       obligations=len(self.run.obligations), missing=self.run.plan_missing_requirements,
                       reason_codes=["budget_exhausted"] if result.get("budget_exhausted") else [])
        return result

    def _update(self, args):
        """Record the proposed obligations, or nothing if any of them is invalid.

        Claim types, statuses and the size of the plan are bounded here. A
        satisfied obligation is the model's claim, never proof of support.
        """
        self.run.plan_calls += 1
        if self.run.plan_calls > _MAX_PLAN_CALLS:
            return {
                "obligations": copy.deepcopy(self.run.obligations),
                "unresolved": self._unresolved_ids(),
                "budget_exhausted": True,
                "coverage": "Plan update budget reached; recorded plan is frozen. Compose from current evidence.",
            }
        # Validate here too: application-owned callers cannot bypass wire checks.
        legacy_surface()[2](ToolCall("plan", "update_plan", json.dumps(args, ensure_ascii=False)))
        proposed, sequence = copy.deepcopy(self.run.obligations), self.run.obligation_seq
        existing = {item["id"]: item for item in proposed}
        is_first_plan = not existing
        for raw in args["obligations"]:
            self._require_citable_labels(raw)
            # IDs in a first plan are the model's own; the application assigns
            # them instead of spending a correction turn.
            if raw.get("id") is not None and not is_first_plan:
                self._revise(self._known(existing, raw["id"]), raw)
                continue
            self._require_complete(raw)
            if len(proposed) >= _MAX_OBLIGATIONS:
                raise FileMemError(
                    "Plan is limited to 12 obligations. Remove duplicate claims "
                    "or update existing IDs instead of adding another obligation.",
                    "invalid_tool", 2,
                )
            sequence += 1
            proposed.append(self._new_obligation(f"o{sequence}", raw))
            existing[proposed[-1]["id"]] = proposed[-1]
        try:
            requirements = bind_plan(self.run.question, proposed)
        except ValueError as exc:
            raise FileMemError(str(exc), "invalid_tool", 2) from exc
        for item in proposed:
            item["evidence_scope"] = scope_fields(item.get("evidence_scope"))
            item["weight"] = importance(item.get("weight", 1.0))
            self.run.obligation_support.check(item)
        self.run.obligations, self.run.obligation_seq = proposed, sequence
        unbound = self._count_missing_requirements()
        result = self._describe(requirements, unbound)
        if is_first_plan and any(raw.get("id") is not None for raw in args["obligations"]):
            result["id_notice"] = (
                "No plan existed yet, so supplied IDs were ignored. Use the application-assigned "
                "IDs above for later updates."
            )
        return result

    def _unresolved_ids(self):
        return [item["id"] for item in self.run.obligations if item["status"] != "satisfied"]

    def _require_citable_labels(self, raw):
        citable = {self.run.labels[item.id] for item in self.run.evidence.values()
                   if 1 <= item.start_line <= item.end_line}
        if not {*raw.get("support_labels", []), *raw.get("counterevidence_labels", [])} <= citable:
            raise FileMemError(
                "Plan labels must reference current citable evidence; read the missing content first.",
                "invalid_tool", 2,
            )

    @staticmethod
    def _known(existing, identifier):
        if identifier not in existing:
            known = ", ".join(sorted(existing)) or "none"
            raise FileMemError(
                "Unknown obligation id. Preserve an existing ID when revising a plan; "
                f"known IDs: {known}.",
                "invalid_tool",
                2,
            )
        return existing[identifier]

    @staticmethod
    def _require_claim_type(claim_type):
        if claim_type not in CLAIM_TYPES:
            raise FileMemError(
                "Unknown claim type. Choose one of: " + ", ".join(CLAIM_TYPES) + ".",
                "invalid_tool", 2,
            )

    def _require_complete(self, raw):
        if not raw.get("claim") or not raw.get("route") or not raw.get("claim_type"):
            raise FileMemError(
                "A new obligation needs claim, route and explicit claim_type.", "invalid_tool", 2
            )
        self._require_claim_type(raw["claim_type"])

    def _revise(self, item, raw):
        """Apply the given fields; a changed claim or scope loses its old support."""
        if raw.get("claim_type") is not None:
            self._require_claim_type(raw["claim_type"])
        if any(key in raw and raw[key] != item.get(key) for key in _IDENTITY_FIELDS):
            item.update(status="open", support_labels=[], counterevidence_labels=[], gaps=[],
                        support_quote=None)
        for key in ("claim", "claim_type", "route", "scope", "set_id", "status"):
            if raw.get(key) is not None:
                item[key] = raw[key]
        for key in ("weight", "evidence_scope", "requirement_ids", "support_quote",
                    "support_labels", "counterevidence_labels", "gaps"):
            if key in raw:
                item[key] = copy.deepcopy(raw[key])
        self.run.obligation_support.check(item)

    def _new_obligation(self, identifier, raw):
        item = {
            "id": identifier,
            "claim": raw["claim"],
            "claim_type": raw["claim_type"],
            "route": raw["route"],
            "scope": raw.get("scope") or "",
            "evidence_scope": scope_fields(raw.get("evidence_scope")),
            "weight": importance(raw.get("weight", 1.0)),
            **({"requirement_ids": list(raw["requirement_ids"])} if "requirement_ids" in raw else {}),
            "set_id": raw.get("set_id"),
            "status": raw.get("status") or "open",
            "support_labels": list(raw.get("support_labels", [])),
            "counterevidence_labels": list(raw.get("counterevidence_labels", [])),
            "gaps": list(raw.get("gaps", [])),
            "support_quote": raw.get("support_quote"),
        }
        self.run.obligation_support.check(item)
        return item

    def _count_missing_requirements(self):
        """Compare the plan with the question's own list; return unbound items."""
        items = self.run.obligations
        unbound = bind_requirements(
            requirement_items(self.run.question),
            [f"{item.get('claim') or ''} {scope_text(item)}" for item in items],
            [item["requirement_ids"] for item in items],
        )
        self.run.plan_required_count = self._explicit_requirement_count()
        self.run.plan_missing_requirements = max(
            0, self.run.plan_required_count - len(items), len(unbound),
            sum(item["requirement_check"]["split_required"] for item in items),
        )
        return unbound

    def _describe(self, requirements, unbound):
        claim_types = {item["claim_type"] for item in self.run.obligations}
        return {
            "obligations": copy.deepcopy(self.run.obligations),
            "unresolved": self._unresolved_ids(),
            "coverage": (
                "Obligations are the model's proposed work items, validated and "
                "bounded by the application; a satisfied obligation is not proof "
                "of factual support."
            ),
            "requested_outcomes": requirements,
            "goal_notice": "These original requested outcomes remain required. Supporting examples or metadata do not replace a requested synthesis, relation or choice.",
            "claim_type_guidance": {
                kind: text for kind, text in _CLAIM_TYPE_GUIDANCE.items() if kind in claim_types},
            "plan_check": {
                "requirements": requirements,
                "atomicity": "not_semantically_verified",
                "explicit_requirements": self.run.plan_required_count,
                "planned_obligations": len(self.run.obligations),
                "missing_requirements": self.run.plan_missing_requirements,
                "unbound_requirements": [index + 1 for index in unbound],
                "method": "numbered_or_bulleted_user_requirements_bound_to_distinct_obligations",
            },
        }

    def _explicit_requirement_count(self):
        """Count only explicit user list items; this is not intent inference."""
        matches = re.findall(
            r"(?m)^\s*(?:[-*]|\d{1,2}[.)])\s+\S",
            self.run.question,
        )
        return len(matches) if len(matches) >= 2 else 0

    def pending_obligations(self, answer=None):
        # Assess a copy: an uncited draft must not erase a valid recorded binding.
        assessed = copy.deepcopy(self.run.obligations)
        for item in assessed:
            self.run.obligation_support.check(item, answer)
        return [
            {
                "id": item["id"],
                "route": item["route"],
                "claim": item["claim"],
                "set_id": item.get("set_id"),
                "status": item["status"],
                "support_check": item["support_check"],
                "gaps": item["gaps"],
            }
            for item in assessed
            if item["status"] != "satisfied"
        ]

    def is_required(self):
        """Conservative detector for questions where one-shot prose is unsafe."""
        return bool(re.search(
            r"\b(?:all|each(?!\s+other\b)|every|average|mean|count|how many|compare|versus|vs\.?|"
            r"find .*\b(?:meets?|qualif|suitable|best)|photo|image|video|"
            r"profil|usually|habits?|patterns?|revisions?|slides?|presentations?|"
            r"across|multiple|reconstruct|reconstruction)\b",
            self.run.question,
            re.IGNORECASE,
        ) or task_control.COMPLEX.search(self.run.question) or task_control.SHARED_MULTI_FACET.search(self.run.question) or task_control.FILTER_TASK.search(self.run.question)
            or task_control.COLLECTION_LOOKUP.search(self.run.question))
