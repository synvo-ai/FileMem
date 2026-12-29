"""Running one tool call under the run's limits and exposure rules."""

import contextlib

from filemem.agent.planning import task_control
from filemem.agent.messages import facade_enabled
from filemem.agent.perception.policy import ESCALATING_TOOLS
from filemem.agent.service import RunService
from filemem.agent.tools.action_record import ActionRecord
from filemem.agent.tools.errors import error_payload, is_recoverable
from filemem.agent.tools.normalization import canonical_arguments
from filemem.agent.tools.request import FOCUSED_TEXT, IMAGE, PDF_PAGES, PDF_TABLE, TEXT
from filemem.errors import FileMemError
from filemem.runs.metrics import measured
from filemem.core.security import filesystem_pass

_MAX_IDENTICAL_CALLS = 4

# Tool name -> (part of the run, method). Every tool a schema exposes is listed
# here; ``search`` also has a plain variant for the older tool surface.
_HANDLERS = {
    "search": ("search_tools", "search"),
    "search_catalog": ("document_tools", "search_catalog"),
    "read_document": ("document_tools", "read_document"),
    "read_documents": ("document_tools", "read_documents"),
    "read_native_units": ("document_tools", "read_native_units"),
    "parse_document": ("document_tools", "parse_document"),
    "ls": ("tools", "run_file_tool"),
    "cd": ("tools", "run_file_tool"),
    "grep": ("tools", "run_file_tool"),
    "find": ("tools", "run_file_tool"),
    "read_file": ("tools", "run_file_tool"),
    "inspect_image": ("image_tools", "inspect_image"),
    "transcribe_audio": ("recording_tools", "transcribe_audio"),
    "screen_video_candidates": ("recording_tools", "screen"),
    "caption_video_sparse": ("recording_tools", "caption"),
    "caption_video_dense": ("recording_tools", "caption"),
    "caption_video_query": ("recording_tools", "caption"),
    "scan_video_keyframes": ("recording_tools", "scan_video_keyframes"),
    "inspect_video": ("recording_tools", "inspect_video"),
    "video_frontier": ("recording_tools", "video_frontier"),
    "watch_video": ("recording_tools", "watch_video"),
    "search_video_memory": ("recording_tools", "search_video_memory"),
    "revisit_video": ("recording_tools", "revisit_video"),
    "analyze_set": ("collection_tools", "analyze_set"),
    "collect": ("collection_tools", "collect"),
    "map_extract": ("collection_tools", "map_extract"),
    "profile_events": ("collection_tools", "profile_events"),
    "verify_event_pattern": ("collection_tools", "verify_event_pattern"),
    "load_skill": ("memory_tools", "load_skill"),
    "recall_observations": ("memory_tools", "recall_observations"),
    "read_result": ("memory_tools", "read_result"),
    "read_evidence": ("memory_tools", "read_evidence"),
    "certify": ("memory_tools", "certify"),
    "lookup_memory": ("memory_tools", "lookup_memory"),
    "update_plan": ("planning_tools", "update_plan"),
    "plan_escalation": ("planning_tools", "plan_escalation"),
    "escalate": ("planning_tools", "escalate"),
}
_READ_HANDLERS = {
    FOCUSED_TEXT: ("document_tools", "read_focused_text"),
    IMAGE: ("image_tools", "read_image"),
    PDF_TABLE: ("pdf_tools", "read_table"),
    PDF_PAGES: ("pdf_tools", "read_pages"),
}
_CONTENT_LOOKUPS = frozenset({
    "read_document", "read_documents", "read_file", "search", "grep", "inspect_image",
    "inspect_video", "video_frontier", "watch_video", "search_video_memory", "revisit_video",
})


class ToolExecution(RunService):
    """Running one tool call under the run's limits and exposure rules."""

    # Documented executor compatibility boundary: a legacy-surface run (older
    # retained workspaces/tests) still accepts the canonical facade names.  The
    # event-ledger tools are deliberately excluded so their exposure is exact.
    _LEGACY_COMPAT_NAMES = frozenset({
        "read", "search", "grep", "analyze_set", "parse_document", "transcribe_audio",
        "caption_video_sparse", "caption_video_dense", "caption_video_query",
        "screen_video_candidates", "update_plan",
    })

    def _exposed_tool_names(self):
        return {
            item.get("function", {}).get("name")
            for item in getattr(self.run, "model_tools", ())
            if isinstance(item, dict)
        }

    def _tool_is_exposed(self, name):
        if name in self._exposed_tool_names():
            return True
        return (
            not facade_enabled(self.run.settings)
            and name in self._LEGACY_COMPAT_NAMES
        )

    @contextlib.contextmanager
    def controller_scope(self):
        """Mark application-owned (never model-chosen) calls made inside the block."""
        self.run._controller_scope = getattr(self.run, "_controller_scope", 0) + 1
        try:
            yield
        finally:
            self.run._controller_scope -= 1

    def _reject_unexposed_tool(self, call):
        """Structured rejection with no side effects for a tool outside this run's list."""
        exposed = sorted(name for name in self._exposed_tool_names() if isinstance(name, str))
        with self.run.metrics.locked(self.run.app.lock):
            # Repeated attempts still spend the bounded tool-call budget.
            self.run.tool_calls += 1
        message = (
            f"Tool {str(call.name)[:80]!r} is not available in this run and was not executed. "
            "Use only the tools exposed in this request: " + ", ".join(exposed) + "."
        )
        self.run.trace.append({
            "model_step": self.run.calls,
            "tool": str(call.name)[:80],
            "arguments": str(call.arguments)[:1000],
            "outcome": "tool_not_exposed",
            "success": False,
            "message": message[:300],
            "selected_evidence": len(self.run.evidence),
        })
        return {"error": {"code": "tool_not_exposed", "message": message}}

    @measured("tools")
    def execute(self, call):
        """Run one tool call and record its outcome and cost."""
        # Only calls by the application itself may use a tool that the model
        # was not offered.
        if not getattr(self.run, "_controller_scope", 0) and not self._tool_is_exposed(call.name):
            return self._reject_unexposed_tool(call)
        if call.name in {"search", "search_catalog", "find", "ls"}:
            self.run.initial_discovery_completed = True
        record = ActionRecord(self.run, call)
        record.open()
        try:
            result = self.dispatch(call)
            if isinstance(result, dict) and self.run.budget.time_reserve_active():
                result = {**result, "finalization_pending": True}
            record.note_result(result)
            if call.name == "search" and not (isinstance(result, dict) and "error" in result):
                if isinstance(result, dict) and not self.run.initial_search_completed:
                    result["media_runtime"] = self.run.capabilities.available()
                self.run.initial_search_completed = True
            return result
        except BaseException as exc:
            record.note_failure(exc)
            raise
        finally:
            record.close()

    @staticmethod
    def yield_tool_batch_after(call, observation):
        """Pause a parallel model batch when discovery returns a new route."""
        if isinstance(observation, dict) and observation.get("finalization_pending") is True:
            return True
        return (
            call.name in {"search", "analyze_set"}
            and isinstance(observation, dict)
            and isinstance(observation.get("media_recovery"), dict)
        )

    def dispatch(self, call):
        # One shared filesystem pass per tool call: ancestor directories are
        # pinned once instead of per catalog row (see security.filesystem_pass).
        with filesystem_pass():
            images = self.run.images.batch_paths(call)
            if images is not None:
                return self.run.images.inspect_batch(call, images)
            return self._dispatch_in_pass(call)

    def _dispatch_in_pass(self, call):
        with self.run.prehashed_check(), self.run.metrics.locked(self.run.app.lock):
            self.run.check(rehash=True)
            self._charge_call()
            if self.run.budget.time_reserve_active():
                return {"skipped": True, "error": {
                    "code": "exploration_complete",
                    "message": "This tool was not executed because the finalization reserve began. "
                               "Answer the original request from existing evidence with explicit gaps.",
                }}
            first_event = len(self.run._superseded_evidence_events)
            request = None
            try:
                request = self.run.requests.normalize(call)
                self._refuse_repetition(request.call)
                self._journal(request.call)
                result = self._serve(request)
                if request.deliver_directly:
                    return result
                return self._deliver(request, result, first_event)
            except FileMemError as exc:
                if not is_recoverable(exc, call.name):
                    raise
                if call.name == "analyze_set" and exc.code in {
                    "evidence_budget_full", "result_storage_full",
                }:
                    self.run.coverage_budget_exhausted = True
                error = error_payload(exc, call.name)
                notice = (request.freshness_notice if request is not None else None
                          ) or self.run.ledger.freshness_notice(first_event)
                if notice:
                    error["freshness_notice"] = notice
                return {"error": error}

    def _charge_call(self):
        """Count this call against the run, or refuse it when nothing is left."""
        if self.run.settings["harness.claim_admissibility"] in {"strict", "evidence_review"}:
            # Greeting exemption ends if the model chooses file/memory tools.
            self.run.claim_gate.enabled = True
        if self.run.finalizing:
            raise FileMemError("Tools are disabled during finalization.", "budget_exhausted", 1)
        if self.run.tool_calls >= self.run.settings["harness.max_tool_calls"]:
            raise FileMemError("Agent tool-call budget exhausted.", "budget_exhausted", 1)
        self.run.tool_calls += 1

    def _refuse_repetition(self, call):
        """Stop a model that keeps sending one identical request."""
        fingerprint = (call.name, canonical_arguments(call))
        if fingerprint == self.run._last_tool_fingerprint:
            self.run._same_tool_streak += 1
        else:
            self.run._last_tool_fingerprint = fingerprint
            self.run._same_tool_streak = 1
        if self.run._same_tool_streak >= _MAX_IDENTICAL_CALLS:
            raise FileMemError(
                "The same tool request was repeated without new evidence. "
                "Stop searching, use the completed evidence, or state the gap.",
                "no_progress",
                1,
            )

    def _journal(self, call):
        """Record the completed prefix before this tool can have any effect."""
        from filemem.runs.recovery import journal_tool

        if call.name != "read_result":
            self.run.tool_results.check_capacity(executed=False)
        self.run.tool_journal_id = journal_tool(self.run)
        if call.name in ESCALATING_TOOLS:
            self.run.escalation_attempted = True

    def _serve(self, request):
        """Run the handler for this request and note what a read made available."""
        read = request.read
        if read is not None and read.looks_at_pixels:
            self.run.tracing.event("escalate", "started", "refine_request")
        result = self._handler(request)(request)
        if read is not None and read.looks_at_pixels:
            self.run.tracing.event("escalate", "completed", "refine_request",
                                   reused=int(bool(result.get("cached"))))
        if read is not None and isinstance(result, dict):
            self.run.read_followup.after_read(read, result)
        return result

    def _handler(self, request):
        name = request.call.name
        if request.read is not None and request.read.route != TEXT:
            part, method = _READ_HANDLERS[request.read.route]
        elif name == "search" and not request.facade:
            part, method = "search_tools", "search_indexed_text"
        else:
            part, method = _HANDLERS[name]
        return getattr(getattr(self.run, part), method)

    def run_file_tool(self, request):
        return self.run.filesystem.execute(request.call.name, request.args)

    def _deliver(self, request, result, first_event):
        """Attach notices, recheck disclosure and store the result for later reads."""
        call = request.call
        if request.argument_notice:
            result["argument_notice"] = request.argument_notice
        if request.controller_notices and isinstance(result, dict):
            result["controller_notice"] = " ".join(dict.fromkeys(request.controller_notices))
        request.freshness_notice = self.run.ledger.freshness_notice(first_event)
        if request.freshness_notice and isinstance(result, dict):
            result["freshness_notice"] = request.freshness_notice
        with self.run.authorize_send():
            # Approve before any tool content can reach the next model step.
            task_control.record_result(self.run, call, request.args, result)
            if call.name in _CONTENT_LOOKUPS:
                self.run.content_lookup_completed = True
            if call.name == "read_result":
                return result
            return self.run.tool_results.remember(
                call.name,
                result,
                args=request.args,
                exact_file=request.facade and call.name == "grep",
            )
