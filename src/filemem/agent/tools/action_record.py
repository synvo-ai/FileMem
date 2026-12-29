"""The trace entry and measured cost of one tool call."""

import json
import math
import time
import uuid

from filemem.errors import FileMemError
from filemem.runs.protocol_trace import TOOL_STAGES

_CAPTION_TOOLS = {"caption_video_sparse", "caption_video_dense", "caption_video_query"}
_CAPTION_COVERAGE = (
    "requested_units", "processed_units", "failed_units", "reused_units",
    "media_budget_exhausted", "media_action_limit_reached", "video_refinement_reserved_seconds",
)
_NO_RESULT = object()


def _or_none(compute):
    """Measurements are optional: a failure leaves the value unknown."""
    try:
        return compute()
    except Exception:
        return None


class ActionRecord:
    """The trace entry and measured cost of one tool call.

    Call ``open`` before the tool runs, then ``note_result`` or
    ``note_failure``, and always ``close``. Measuring never changes the
    outcome of the tool.
    """

    def __init__(self, run, call):
        self.run, self.call = run, call
        self.stage = TOOL_STAGES.get(call.name)
        self.failure = None
        self.result = _NO_RESULT
        self.entry = {
            "model_step": run.calls,
            "tool": call.name,
            "arguments": str(call.arguments)[:1000],
            "outcome": "ok",
        }

    def open(self):
        if self.stage:
            self.run.tracing.event(self.stage, "started", self.call.name)
        self._evidence_before = len(self.run.evidence)
        self._started = self.run.clock()
        # The run clock may be replaced in tests; costs use real time.
        self._wall_started = _or_none(time.perf_counter)
        costs = self.run.action_costs
        self.entry.update(
            success=False, cost_metric="action_wall_ms",
            cost_key=_or_none(lambda: costs.cost_key(self.call)),
            cost_profile_key=_or_none(lambda: costs.query_shape_cost_key(self.call)),
        )
        self._usage_id = uuid.uuid4().hex
        self._usage = {
            "run_id": self.run.id, "stage": "query", "status": "pending",
            "accounting_role": "envelope",
            "tool": self.call.name, "metric": "action_wall_ms",
            "cost_key": self.entry["cost_key"], "cost_profile_key": self.entry["cost_profile_key"],
        }
        with self.run.metrics.locked(self.run.app.lock), self.run.app.store.db:
            self.run.app.store.db.execute(
                "INSERT INTO usage_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self._usage_id, None, None, None, "action", None, None, None,
                 time.time(), 0, None, None, None, None, None, json.dumps(self._usage)),
            )

    def note_result(self, result):
        self.result = result
        if isinstance(result, dict) and self.call.name in _CAPTION_TOOLS:
            self.entry["result_status"] = result.get("status")
            self.entry["evidence_added"] = len(self.run.evidence) - self._evidence_before
            coverage = result.get("coverage")
            if isinstance(coverage, dict):
                self.entry.update(
                    {key: coverage[key] for key in _CAPTION_COVERAGE if key in coverage})
        if isinstance(result, dict) and "error" in result:
            self.entry["outcome"] = result["error"]["code"]
            self.entry["message"] = result["error"]["message"][:300]
        else:
            self.entry["success"] = True

    def note_failure(self, error):
        self.failure = error
        self.entry["success"] = False
        if isinstance(error, FileMemError):
            self.entry.update(outcome=error.code, message=str(error)[:300])
        else:
            self.entry.update(
                outcome="failed" if isinstance(error, Exception) else "interrupted",
                error_type=type(error).__name__)

    def close(self):
        """Finish the record; raise its own failure only if the tool had none."""
        self._clear_journal()
        self.entry["selected_evidence"] = len(self.run.evidence)
        self.entry["seconds"] = _or_none(lambda: round(self.run.clock() - self._started, 2))
        self.run.trace.append(self.entry)
        if self.stage:
            succeeded = self.entry["success"]
            self.run.tracing.event(
                self.stage, "completed" if succeeded else "failed", self.call.name,
                model_steps=self.run.calls, tool_calls=self.run.tool_calls,
                evidence=len(self.run.evidence),
                reason_codes=[] if succeeded else [self.entry["outcome"]])
        self._trace_content()
        self._save_usage()
        if self._own_failure is not None:
            raise self._own_failure

    _own_failure = None

    def _clear_journal(self):
        from filemem.runs.recovery import clear_journal

        try:
            clear_journal(self.run, self.run.tool_journal_id)
        except BaseException as exc:
            self._note_own_failure(exc, "cleanup_error_type", "cleanup_failed")
        finally:
            self.run.tool_journal_id = None
            self.run.tool_checkpoint = None

    def _trace_content(self):
        if self.result is _NO_RESULT:
            return
        try:
            self.run.tracing.content({
                "event": "tool_result_content",
                "model_step": self.run.calls,
                "tool": self.call.name,
                "arguments": self.call.arguments,
                "result": self.result,
            })
        except BaseException as exc:
            self._note_own_failure(exc, "trace_error_type", "trace_failed")

    def _note_own_failure(self, error, key, outcome):
        self.entry["success"] = False
        self.entry[key] = type(error).__name__
        if self.entry["outcome"] == "ok":
            self.entry["outcome"] = outcome
        if self.failure is None:
            self.failure = self._own_failure = error

    def _save_usage(self):
        elapsed = _or_none(lambda: (time.perf_counter() - self._wall_started) * 1000)
        is_valid = elapsed is not None and math.isfinite(elapsed) and elapsed >= 0
        self.entry["wall_ms"] = elapsed if is_valid else None
        if not is_valid:
            return
        self._usage.update(
            status=self.entry["outcome"], success=self.entry["success"], wall_ms=elapsed)
        with self.run.app.lock, self.run.app.store.db:
            self.run.app.store.db.execute(
                "UPDATE usage_records SET duration_ms=?, detail=? WHERE id=?",
                (elapsed, json.dumps(self._usage), self._usage_id),
            )
