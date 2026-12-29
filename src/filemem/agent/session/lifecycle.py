"""Running a strategy to its final event."""

import json
import re
from dataclasses import asdict

from filemem.agent.planning import task_control
from filemem.agent.answers.wording.coverage import has_coverage_disclosure
from filemem.agent.messages import retain_history
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.knowledge.policy import working_state


class RunLifecycle(RunService):
    """Running a strategy to its final event."""

    def events(self, strategy, draft):
        """Yield progress, drafts and tool events, then exactly one final event."""
        from filemem.harness import ToolCallingStrategy

        self.run.checkpoint_supported = type(strategy) is ToolCallingStrategy
        stream = None
        try:
            stream = strategy.run(self.run.messages, self.run)
            yield {
                "type": "progress",
                "run_id": self.run.id,
                "message": "Agent started; use /cancel to request cancellation.",
            }
            shows_drafts = (draft and not self.run.claim_gate.enabled
                            and self.run.settings.get("models.answering.stream", True))
            shown_evidence = None
            for event in self._controlled(stream):
                kind = event["type"]
                if kind == "candidate":
                    yield self._publish(event, strategy)
                    return
                if kind == "delta":
                    if not shows_drafts:
                        continue
                    current = tuple(self.run.evidence)
                    if current != shown_evidence:
                        self.run.check()
                        yield self._evidence_event()
                        shown_evidence = current
                    self.run.check()
                elif kind == "draft_reset":
                    self._trace_reset(event)
                elif kind not in {"progress", "tool"}:
                    raise FileMemError("Unsupported agent event.", "policy_error", 1)
                yield event
            raise FileMemError("Agent ended without a final answer.", "provider_error", 1)
        except FileMemError as exc:
            self._trace_failure(exc)
            decision_id = self._offer_recovery(strategy, exc)
            if decision_id is None:
                raise
            raise FileMemError(
                str(exc)
                + f" Recovery decision {decision_id}: use filemem recovery show {decision_id}, then approve or decline. Retry may incur duplicate provider charges.",
                exc.code,
                exc.exit_code,
                trace=self.run.trace,
                details=exc.details,
            ) from exc
        finally:
            try:
                close = getattr(stream, "close", None)
                if close:
                    close()
            finally:
                self._release()

    def _controlled(self, stream):
        """Check cancellation and deadline per event; end with a salvaged answer.

        These checks need no application lock. Taking it for every streamed
        chunk would stall this draft behind the tools of another run.
        """
        try:
            for event in stream:
                self.run.check_control()
                yield event
        except FileMemError as exc:
            salvaged = self.run.salvage.candidate(exc)
            if salvaged is None:
                raise
            yield salvaged

    def _evidence_event(self):
        return {
            "type": "evidence",
            "items": [
                {"label": self.run.labels[item.id], **asdict(item)}
                for item in self.run.evidence.values() if 1 <= item.start_line <= item.end_line
            ],
        }

    def _publish(self, event, strategy):
        """Validate a candidate answer, save the session and return the final event."""
        from filemem.runs.protocol_trace import snapshot

        self.run.tracing.event("publish", "started", "publish")
        answer = event["answer"]
        self.run.validate_answer(answer)  # Strategies cannot bypass the gate.
        has_partial_profile = (
            not self.run.claim_gate.enabled and self.run.profile.is_required()
            and self.run.profile.is_scoped_partial(answer)
        )
        if self.run.claim_gate.enabled:
            answer = self.run.claim_gate.result["answer"]
        if self.run.profile_navigation_unmet and not has_coverage_disclosure(answer):
            answer = answer.rstrip() + "\n\n" + self.run.profile.PROFILE_NAVIGATION_LIMITATION
        with self.run.app.lock:
            self.run.check(rehash=True)
            result = self.run.final_result.build(
                answer, strategy, repaired=bool(event.get("repaired")),
                has_partial_profile=has_partial_profile)
            obligations = result["obligations"]["items"]
            if self.run.settings["harness.claim_admissibility"] == "strict":
                task_control.finalize(self.run, result)
            if self.run.session:
                self._save_session(result["answer"], obligations)
            self.run.app.active_runs.pop(self.run.id, None)
        result["agent"]["answering_usage"] = self._answering_usage()
        result["agent"]["timings"] = self.run.metrics.snapshot()
        self.run.trace.append({"event": "timings", "timings": result["agent"]["timings"]})
        outcome = result.get("outcome")
        self.run.tracing.event(
            "publish", outcome if outcome in {"partial", "insufficient", "answered"} else "completed", "publish")
        result["protocol_trace"] = snapshot(self.run)
        return {"type": "final", "result": result, "trace": self.run.trace}

    def _save_session(self, answer, obligations):
        state = self.run.working_state
        if self.run.tool_calls or self.run.obligations:
            state = working_state.build(self.run.question, obligations, self.run.results)
        self.run.app.sessions[self.run.session] = {
            "history": retain_history(self.run.history, self.run.question, answer),
            "lineage": list(self.run.lineage.values()),
            "used_memory": self.run.used_memory,
            "filesystem": dict(self.run.filesystem.observations),
            "cwd": self.run.filesystem.cwd,
            "busy": False,
            "retained": self.run.retained,
            "results": self.run.results,
            "working_state": state,
        }
        try:
            self.run.app.save_session(self.run.session)
        except Exception:
            self.run.app.sessions[self.run.session] = {
                **self.run.previous_session,
                "busy": True,
                "run_id": self.run.id,
            }
            raise

    def _answering_usage(self):
        from filemem.knowledge.analysis.action_costs import usage_summary

        with self.run.app.lock:
            rows = self.run.app.store.db.execute(
                "SELECT * FROM usage_records WHERE operation='answering' "
                "AND json_extract(detail, '$.run_id')=? ORDER BY started_at,id", (self.run.id,),
            )
            return usage_summary(
                ({**dict(row), "detail": json.loads(row["detail"])} for row in rows), ordered=True)

    def _trace_reset(self, event):
        """Record why a draft was withdrawn, without its text."""
        entry = {"model_step": self.run.calls, "event": event["message"]}
        validation = event.get("validation")
        if isinstance(validation, dict):
            entry["validation"] = {
                "code": str(validation.get("code", ""))[:80],
                "message": str(validation.get("message", ""))[:800],
            }
            reasons = validation.get("scope_issue_reasons")
            if isinstance(reasons, list):
                entry["validation"]["scope_issue_reasons"] = [
                    reason for reason in reasons[:8]
                    if isinstance(reason, str) and re.fullmatch(r"[a-z0-9_]{1,80}", reason)
                ]
        self.run.trace.append(entry)

    def _trace_failure(self, error):
        from filemem.runs.protocol_trace import snapshot

        self.run.trace.append(
            {"model_step": self.run.calls, "error": error.code, "message": str(error)})
        if "publish" in self.run.protocol_stage_states:
            self.run.tracing.event("publish", "failed", "publish", reason_codes=[error.code])
        protocol = snapshot(self.run, failure_code=error.code)
        self.run.trace.append({"event": "protocol_trace", "protocol_trace": protocol})
        # Trace readers expect the timings entry last.
        self.run.trace.append(
            {"event": "timings", "timings": self.run.metrics.snapshot(), "error": error.code})
        error.details = {**(error.details or {}), "protocol_trace": protocol}
        error.trace = self.run.trace

    def _offer_recovery(self, strategy, error):
        from filemem.runs.recovery import offer

        if getattr(strategy, "external_client", False):
            return None
        try:
            return offer(self.run, error) or None
        except Exception:
            return None

    def _release(self):
        self.run.media_decode_cache.clear()
        with self.run.app.lock:
            self.run.app.active_runs.pop(self.run.id, None)
            session = self.run.app.sessions.get(self.run.session, {}) if self.run.session else {}
            if session.get("run_id") == self.run.id:
                session["busy"] = False
