"""One model request: retries, streaming and accounting."""

import copy
import sys

from filemem.providers import request_budget
from filemem.agent.model.response import ModelResponse
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.harness.contracts import ModelFinalization, ModelRetry, ModelUsage
from filemem.providers.retry import retry_stream

_MAX_STREAM_WAIT_SECONDS = 60
_FAILURE_KINDS = {
    "Model returned no text.": "empty_model_response",
    "Oversized tool call.": "oversized_tool_call",
    "Model response exceeded 32,000 characters.": "oversized_model_response",
    "Invalid or oversized agent turn.": "invalid_agent_turn",
}


class ModelTurns(RunService):
    """One model request: retries, streaming and accounting."""

    def model_turn(self, messages):
        self.run.checkpoint_failed = False
        self.run.check()
        self._add_loaded_skills(messages)
        self._require_step()
        self._decide_finalizing()
        if self.run.finalizing:
            messages = self.run.budget.finalization_context(messages)
        else:
            messages = self.run.compact_context(messages)
        self._measure_context(messages)
        if self.run.settings.get(request_budget.WINDOW) or self.run.settings.get(request_budget.OUTPUT):
            self.run.trace.append({"event": "context_budget", **self.run.context_budget})
        if not self.run.context_budget["fits"]:
            request_budget.enforce(self.run.settings, messages, self.run.model_tools)
        if not callable(getattr(self.run.gateway, "turn", None)):
            raise FileMemError(
                "This gateway does not implement tool-calling turns. Choose harness.strategy single_pass explicitly if required.",
                "unsupported",
                6,
            )
        try:
            try:
                yield from self._attempts(messages)
            except FileMemError as exc:
                if exc.code != "finalization_reserved":
                    raise
                yield from self._synthesize_now(messages)
        except FileMemError as exc:
            self.run.checkpoint_failed = exc.code == "provider_error"
            raise

    def _add_loaded_skills(self, messages):
        for skill_id in sorted(self.run.loaded_skills - self.run.injected_skills):
            skill = self.run.skills.load(skill_id)
            messages[0]["content"] += f"\n\n## Loaded skill: {skill_id}\n" + skill["content"]
            self.run.injected_skills.add(skill_id)

    def _require_step(self):
        if self.run.calls >= self.run.settings["harness.max_steps"]:
            raise FileMemError("Agent model-step budget exhausted.", "budget_exhausted", 1)

    def _decide_finalizing(self):
        """Decide whether this turn must answer; a repair permit defers that once."""
        permit = self.run.repair_permit
        self.run.checkpoint_repair_permit = permit
        self.run.repair_permit = False
        must_answer = self.run.final_answer_only
        self.run.final_answer_only = False
        # The flag describes one turn. budget_status() reads it, so a stale
        # value would make a single forced answer last for the rest of the run.
        self.run.finalizing = False
        self.run.finalizing = must_answer or self.run.budget.time_reserve_active() or (
            self.run.budget_status()["finalizing"] and not permit
        )

    def _measure_context(self, messages):
        self.run.context_budget = request_budget.measure(
            self.run.settings, messages, self.run.model_tools)

    def _attempts(self, messages):
        """Send one request, again after a transient failure.

        The messages and the tool choice stay the same across retries; only the
        next successful loop step may change them.
        """
        for event in retry_stream(
            lambda: self._attempt(messages), self.run.budget.check_before_turn,
            lambda delay: self.run.calls < self.run.settings["harness.max_steps"]
            and self.run.deadline - self.run.clock() > delay,
        ):
            if isinstance(event, ModelRetry) and event.phase == "backoff":
                self.run.model_retries += 1
            yield event

    def _synthesize_now(self, messages):
        """Ask for the final answer after the time reserve interrupted a request.

        This is a new call within the same limits, not a replay. Unfinished text
        and pending tool calls of the interrupted request are dropped.
        """
        self.run.check(rehash=True)
        self.run.finalizing = True
        self.run.trace.append({"event": "finalization_reserved",
                               "seconds_remaining": max(0, self.run.deadline - self.run.clock())})
        yield ModelFinalization()
        messages = self.run.budget.finalization_context(messages)
        self._measure_context(messages)
        request_budget.enforce(self.run.settings, messages, self.run.model_tools)
        yield from self._attempts(messages)

    def _attempt(self, messages):
        self.run.check(rehash=True)
        self._require_step()
        self.run.calls += 1
        settings, tools = self._request_options()
        page_is_required = self.run.coverage_followup_required
        from filemem.runs.action_costs import record_model_attempt
        from filemem.runs.recovery import clear_journal, journal

        # Both records are written before the request is sent. A crash then
        # leaves an attempt of unknown outcome, not a free success or a
        # permission to send the request again.
        journal_id = journal(self.run)
        accounting = record_model_attempt(
            self.run.app, run_id=self.run.id, model_step=self.run.calls, settings=settings,
            messages=messages, tools=tools, purpose="answering", finalizing=self.run.finalizing)
        usage = accounting.__enter__()
        self._trace_request(settings, messages, tools)
        response = ModelResponse(self.run.seen_call_ids, allows_tools=not self.run.finalizing)
        stream, status = None, "completed"
        try:
            stream = self.run.gateway.turn(
                settings, messages, tools, self.run.authorize_send, self.run.budget.check_during_turn)
            for event in self.run.metrics.iterate(stream):
                self.run.budget.check_during_turn()
                response.add(event)
                if isinstance(event, str):
                    yield event
                elif isinstance(event, ModelUsage):
                    usage.update(response.usage)
                    self.run.trace.append(
                        {"event": "model_usage", "model_step": self.run.calls, **response.usage})
            # The journal ends before any tool, verifier or publication can run.
            clear_journal(self.run, journal_id)
            journal_id = None
            self.run.seen_call_ids.update(response.call_ids)
            self.run.turn_planner.require_pending_call(
                response.calls, page_was_required=page_is_required)
            if response.calls is not None:
                yield response.calls
        except FileMemError as exc:
            status = exc.code
            self._trace_failure(exc)
            raise
        except BaseException as exc:
            status = type(exc).__name__
            raise
        finally:
            try:
                clear_journal(self.run, journal_id)
            finally:
                try:
                    if stream is not None:
                        stream.close()
                finally:
                    accounting.__exit__(*sys.exc_info())
                    self.run.tracing.content({
                        "event": "model_response_content",
                        "model_step": self.run.calls,
                        "status": status,
                        "text": "".join(response.text),
                        "tool_calls": response.received_calls,
                    })

    def _request_options(self):
        """Return the gateway settings and tools for the next request."""
        from filemem.harness.reasoning_schedule import request_settings

        seconds = self.run.deadline - self.run.clock()
        if not self.run.finalizing:
            seconds -= self.run.budget.time_reserve_seconds()
        if self.run.settings.get("models.answering.stream", True):
            seconds = min(_MAX_STREAM_WAIT_SECONDS, seconds)
        tool_choice, tools = self.run.turn_planner.choose()
        settings = {**self.run.settings, "_request_timeout": max(0.1, seconds)}
        response_format = self.run.ledger_format.take()
        if response_format is None:
            settings["_tool_choice"] = tool_choice
        else:
            settings["_response_format"], tools = response_format, None
        settings, phase = request_settings(
            settings, tools,
            repairing=bool(self.run.planning_followup_required or self.run.coverage_followup_required
                           or self.run.checkpoint_repair_permit),
        )
        if self.run.settings.get("models.answering.reasoning_schedule", "fixed") == "adaptive":
            from filemem.providers.reasoning import request_options
            self.run.trace.append({
                "event": "reasoning_schedule", "model_step": self.run.calls,
                "phase": phase, "requested": request_options(settings),
            })
        return settings, tools

    def _trace_request(self, settings, messages, tools):
        streams = bool(settings.get("models.answering.stream", True))
        self.run.tracing.content({
            "event": "model_request_content",
            "model_step": self.run.calls,
            "model": settings["models.answering.model"],
            "stream": streams,
            "tool_choice": settings.get("_tool_choice", "auto"),
            "parallel_tool_calls": bool(
                settings.get("models.answering.parallel_tool_calls", False)
            ),
            "stream_usage": bool(
                streams and settings.get("models.answering.stream_usage", False)),
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
        })

    def _trace_failure(self, error):
        failure = {"event": "model_failure", "model_step": self.run.calls,
                   "code": error.code, "failure_kind": _FAILURE_KINDS.get(str(error), "other")}
        if error.details and "stream_shape" in error.details:
            failure["stream_shape"] = error.details["stream_shape"]
        self.run.trace.append(failure)

    def complete_model_stage(self, settings, messages, authorize_send, *, purpose):
        """Account one existing complete-only verifier send, without retry.

        Keep the text-returning gateway API. A request-local telemetry sink
        retains reported usage; absent counts remain unknown without estimates.
        """
        from filemem.runs.action_costs import record_model_attempt
        with record_model_attempt(
                self.run.app, run_id=self.run.id, model_step=self.run.calls, settings=settings,
                messages=messages, purpose=purpose, operation="verification") as usage:
            sampling = ({"_text_sampling_mode": "greedy"}
                        if settings.get("models.answering.review_sampling_mode", "greedy") == "greedy" else {})
            text = self.run.gateway.complete(
                {**settings, **sampling, "_completion_usage_sink": usage}, messages, authorize_send)
        # Opt-in private diagnostics only: the verifier's request and verdict, so
        # rejected claims can be audited alongside the answering transcript.
        self.run.tracing.content({
            "event": "verification_content",
            "model_step": self.run.calls,
            "purpose": purpose,
            "messages": messages,
            "response": text,
        })
        return text
