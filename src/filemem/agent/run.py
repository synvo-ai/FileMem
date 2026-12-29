"""The application-owned run that a replaceable strategy drives."""

import copy
import json
import re
import time

from filemem.agent.planning import task_control
from filemem.agent.evidence.file_stamp import stamp
from filemem.agent.messages import (
    PROFILE_BOUNDARY_NOTICE,
    compose_agent_messages,
    facade_enabled,
    legacy_tools,
)
from filemem.agent.services import RunServices
from filemem.agent.state import RunState
from filemem.agent.tools.execution import ToolExecution
from filemem.claims.gate import ClaimGate
from filemem.errors import FileMemError
from filemem.claims.evidence_review import EvidenceReviewGate
from filemem.files.filesystem_tools import FilesystemTools
from filemem.harness.facade import tool_schemas as facade_tool_schemas
from filemem.knowledge.policy import working_state
from filemem.prompts import agent_profile_manifest, content as prompt_content, strict_claim_content
from filemem.core.skills import SkillRegistry

_MAX_QUESTION_CHARS = 4000


class AgentRun(RunState, RunServices):
    """One question being answered.

    The run pins its settings and data versions when it starts. ``RunState``
    holds what it remembers and ``RunServices`` the parts that do the work.
    Strategies in ``filemem.harness`` use only the methods of this class.
    """

    def __init__(self, app, question, session, clock=time.monotonic, continuation=None,
                 trace_content=False):
        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > _MAX_QUESTION_CHARS
        ):
            raise FileMemError("Question must be 1–4000 characters.")
        if session and not re.fullmatch(r"[a-f0-9]{32}", session):
            raise FileMemError("Session ID must be a 32-character hex identifier.")
        super().__init__(question, session, clock, trace_content)
        self.app = app
        with app.lock:
            self._pin_settings(continuation)
            self._load_tools(continuation)
            self._open_session()
            self._compose_messages()
            if continuation and continuation.get("checkpoint") is not None:
                from filemem.runs.checkpoint import restore
                restore(self, continuation["checkpoint"])
            self.check(rehash=True)
            self._announce()

    def _pin_settings(self, continuation):
        self.settings = self.app.store.settings()
        self.certification_snapshot = self.app.certification_snapshot()
        if continuation:
            self.settings = dict(continuation["settings"])
            self.calls = continuation["model_calls"]
            self.tool_calls = continuation["tool_calls"]
            self.prior_seconds = continuation["seconds"]
            self.parent_run = continuation["run_id"]

    def _load_tools(self, continuation):
        """Select the skills, prompts and tool schemas for this run."""
        uses_facade = facade_enabled(self.settings)
        self.skills = SkillRegistry(
            self.app.root, self.settings.get("harness.skills", "") if uses_facade else "")
        self.loaded_skills = set()
        self.injected_skills = set()
        self.loaded_skill_bytes = 0
        self.prompt_profile = self.settings.get("harness.prompt_profile", "core")
        if uses_facade:
            self.prompt_manifest.extend(agent_profile_manifest(self.prompt_profile))
        if self.skills.catalog():
            self.prompt_manifest.extend(self.skills.manifest())
        if continuation and self.prompt_manifest != continuation.get("prompts"):
            raise FileMemError(
                "Recovery prompt assets changed; start a new request.",
                "state_changed", 4,
            )
        self.model_tools = facade_tool_schemas(
            strict_json_schema=self.settings.get("models.answering.strict_tool_schema", False),
            skills=self.skills.catalog(),
        ) if uses_facade else legacy_tools()
        if not self.settings["models.answering.model"]:
            raise FileMemError(
                "No answering model configured. Run filemem config.",
                "setup_required",
                2,
            )

    def _open_session(self):
        """Take over the history, results and inputs of the session so far."""
        self.revision = self.app.store.revision()
        previous = self.app.load_session(self.session) if self.session else {}
        saved = self.app.store.db.execute(
            "SELECT expires_at FROM retained_sessions WHERE id=?", (self.session,)
        ).fetchone() if self.session else None
        # The expiry is pinned once: reading or a long answer cannot extend it.
        self.session_expires_at = saved[0] if saved else None
        self.previous_session = previous
        self.retained = previous.get("retained", self.settings["sessions.mode"] == "retained")
        if previous.get("busy"):
            raise FileMemError("This session already has an active answer.")
        if self.session:
            self.app.make_room_for_session(self.session)
        self.history = list(previous.get("history", []))
        self.results = copy.deepcopy(previous.get("results", {}))
        try:
            self.working_state = working_state.validate(previous.get("working_state"), self.results)
        except (KeyError, TypeError, ValueError) as exc:
            raise FileMemError("Session working state is corrupt or incompatible.", "session_unavailable", 1) from exc
        self.filesystem = FilesystemTools(self, previous)
        self.lineage = {item.id: item for item in previous.get("lineage", [])}
        self.used_memory = previous.get("used_memory", False)
        self.stamps = {item.id: stamp(item.path) for item in self.lineage.values()}
        self.deadline = self.clock() + self.settings["harness.max_seconds"] - self.prior_seconds

    def _compose_messages(self):
        """Build the first request and choose how claims are checked."""
        self.knowledge = self.app.knowledge
        self.gateway = self.app.gateway
        mode = self.settings["harness.claim_admissibility"]
        self.claim_gate = EvidenceReviewGate(self) if mode == "evidence_review" else ClaimGate(self)
        self.messages = compose_agent_messages(
            self.knowledge.assemble_context(self.question, [], [], self.history).messages,
            [tool["function"]["name"] for tool in self.model_tools],
            facade_enabled(self.settings),
            self.skills.catalog(),
            self.prompt_profile,
        )
        if mode == "citation_only" and self._announces_profile_boundary():
            self._insert_before_question(PROFILE_BOUNDARY_NOTICE)
        if self.working_state is not None:
            self._insert_before_question(
                prompt_content("working_state") + "\n"
                + json.dumps({"working_state": self.working_state}, ensure_ascii=False))
        if mode == "strict":
            verifier = self.settings.get("harness.strict_verifier", "deterministic")
            self.messages[0]["content"] += (
                "\n\n" + strict_claim_content(verifier, self.settings) + "\nSTRICT_VERIFIER=" + verifier)
            planning = task_control.planning_message(self)
            if planning:
                self.messages.append({"role": "user", "content": planning})
        elif mode == "evidence_review":
            self.messages[0]["content"] += "\n\n" + prompt_content("evidence_draft")
            self.finalize_prompt += "\n\n" + prompt_content("evidence_draft")

    def _announces_profile_boundary(self):
        """Whether to name the set requirement of pattern questions up front.

        The answer checks enforce it anyway; saying so early saves drafts.
        """
        return (
            self.prompt_profile == "batch"
            and facade_enabled(self.settings)
            and self.profile.is_required()
            and any(tool.get("function", {}).get("name") == "analyze_set" for tool in self.model_tools)
        )

    def _insert_before_question(self, content):
        self.messages.insert(max(1, len(self.messages) - 1), {"role": "user", "content": content})

    def _announce(self):
        """Mark the session as busy and make the run visible to the application."""
        if self.session:
            with self.app.store.db:
                self.app.store.db.execute(
                    "INSERT OR IGNORE INTO session_ids VALUES(?)", (self.session,)
                )
            self.app.sessions[self.session] = {**self.previous_session, "busy": True, "run_id": self.id}
        self.app.active_runs[self.id] = (self.session, self.cancelled)
        self.app._run_views.add(self)

    def check_control(self):
        """Poll cancellation each event and revision between stream chunks."""
        return self.access.check_control()

    def check(self, rehash=False, filesystem=True, inputs=True):
        return self.access.check(rehash, filesystem, inputs)

    def authorize_send(self):
        return self.access.authorize_send()

    def budget_status(self):
        """Read-only accounting; the application enforces finalization itself."""
        return self.budget.budget_status()

    def permit_citation_repair(self):
        """Allow the next turn to use tools for a citation repair when budget permits."""
        return self.budget.permit_citation_repair()

    def checkpoint_loop(self, messages, state):
        return self.checkpoints.checkpoint_loop(messages, state)

    def checkpoint_tools(self, messages, state, pending, replan):
        return self.checkpoints.checkpoint_tools(messages, state, pending, replan)

    def checkpoint_automatic_action(self, call):
        """Prepare a recovery copy; the checked execute boundary journals it."""
        return self.checkpoints.checkpoint_automatic_action(call)

    def events(self, strategy, draft):
        return self.lifecycle.events(strategy, draft)

    def model_turn(self, messages):
        return self.model.model_turn(messages)

    def complete_model_stage(self, settings, messages, authorize_send, *, purpose):
        """Account one existing complete-only verifier send, without retry."""
        return self.model.complete_model_stage(settings, messages, authorize_send, purpose=purpose)

    def claim_submission_prompt(self, reason):
        """Exact available bindings for one bounded structured-submission retry."""
        return self.claim_prompts.claim_submission_prompt(reason)

    def claim_evidence_prompt(self):
        return self.claim_prompts.claim_evidence_prompt()

    def record_claim_feedback(self, messages):
        """Register only the runner-created draft/assessment pair for projection."""
        return self.claim_prompts.record_claim_feedback(messages)

    def finish_planning_incomplete(self):
        """Close exhausted planning, never its unmet requirement or evidence gap."""
        return self.plan.finish_planning_incomplete()

    def task_review_prompt(self, answer):
        return self.plan.task_review_prompt(answer)

    def pending_obligations(self, answer=None):
        return self.plan.pending_obligations(answer)

    def compact_context(self, messages):
        """Preserve pairing and full lineage; prefer shortening oldest results."""
        return self.context.compact_context(messages)

    def execute(self, call):
        return self.tools.execute(call)

    @staticmethod
    def yield_tool_batch_after(call, observation):
        """Pause a parallel model batch when discovery returns a new route."""
        return ToolExecution.yield_tool_batch_after(call, observation)

    def validate_answer(self, answer, *, waive_soft=False):
        """Publication gate."""
        return self.answer.validate_answer(answer, waive_soft=waive_soft)

    def unverified_draft_after_abstention(self):
        """Strict + advisory gates: the cited prose draft a format turn abstained on."""
        return self.answer.unverified_draft_after_abstention()

    def sanitize_answer_draft(self, answer):
        """Drop citation labels that name no evidence in this run."""
        return self.answer.sanitize_answer_draft(answer)

    def controller_scope(self):
        """Mark application-owned (never model-chosen) calls made inside the block."""
        return self.tools.controller_scope()

    def prehashed_check(self):
        """Prepare one unlocked prehash for the next ``check(rehash=True)`` here."""
        return self.access.prehashed_check()

    def _relative(self, item):
        return self.ledger._relative(item)

    def _advisory_gates_active(self):
        return self.answer._advisory_gates_active()
