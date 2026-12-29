"""Recording loop state so an interrupted run can be resumed on approval."""

import copy
import json
import re

from filemem.agent.service import RunService
from filemem.harness.contracts import ToolCall


class LoopCheckpoints(RunService):
    """Recording loop state so an interrupted run can be resumed on approval."""

    def checkpoint_loop(self, messages, state):
        # Completed paired exchanges only; serialized at eligible pre-send or
        # caught-failure boundaries, never per token or for ephemeral sessions.
        if self.run.checkpoint_supported and self.run.retained and self.run.session:
            self.run.loop_checkpoint = {"messages": messages, "state": state}

    def checkpoint_tools(self, messages, state, pending, replan):
        if not (self.run.checkpoint_supported and self.run.retained and self.run.session):
            return
        # Only the recovery copy receives synthetic failures. Never mutate the
        # live conversation or treat an unknown/unfinished result as evidence.
        closed = list(messages)
        for index, call in enumerate(pending):
            closed.append({
                "role": "tool", "tool_call_id": call.id,
                "content": json.dumps({"error": {
                    "code": "tool_interrupted" if index == 0 else "tool_not_executed",
                    "message": (
                        "Execution was interrupted; outcome is unknown and partial results are unavailable. "
                        "The tool may have completed or incurred charges. It was not replayed."
                        if index == 0 else
                        "This remaining batch call was not executed after an interruption."
                    ) + " This is not evidence. Replan from completed results; any new call requires normal checks.",
                }}),
            })
        if replan:
            closed.append({"role": "user", "content": self.run.no_progress_prompt})
        self.run.tool_checkpoint = {"messages": closed, "state": state,
                                "repair_permit": self.run.repair_permit}

    def checkpoint_automatic_action(self, call):
        """Prepare a recovery copy; the checked execute boundary journals it.

        True means a complete prefix was prepared, not that persistence has
        succeeded. Automatic actions have no native assistant/tool exchange.
        Their unknown outcome therefore belongs in a user diagnostic, never a
        fabricated tool result or a replayable pending request.
        """
        self.run.tool_checkpoint = None
        if not (self.run.checkpoint_supported and self.run.retained and self.run.session):
            return False
        boundary = self.run.loop_checkpoint
        gate = self.run.claim_gate
        if not (isinstance(call, ToolCall) and isinstance(call.name, str)
                and re.fullmatch(r"[a-z_]{1,64}", call.name)
                and isinstance(boundary, dict)
                and isinstance(boundary.get("messages"), list)
                and boundary["messages"]
                and isinstance(boundary.get("state"), dict)
                and gate.escalation_actions
                and type(gate.escalation_round) is int
                and gate.escalation_round == self.run.claim_continuations
                and gate.escalation_progress):
            return False
        # Reject unfinished or orphaned native exchanges even if a caller
        # supplied an invalid loop snapshot. Recovery must start paired.
        pending = set()
        seen = set()
        for message in boundary["messages"]:
            if not isinstance(message, dict):
                return False
            role = message.get("role")
            if role == "tool":
                identifier = message.get("tool_call_id")
                if not isinstance(identifier, str) or identifier not in pending:
                    return False
                pending.remove(identifier)
                continue
            if pending or role not in {"system", "user", "assistant"}:
                return False
            calls = message.get("tool_calls")
            if calls is not None:
                if role != "assistant" or not isinstance(calls, list):
                    return False
                for native in calls:
                    identifier = native.get("id") if isinstance(native, dict) else None
                    if not isinstance(identifier, str) or not identifier or identifier in seen:
                        return False
                    seen.add(identifier)
                    pending.add(identifier)
        if pending:
            return False
        closed = copy.deepcopy(boundary["messages"])
        closed.append({"role": "user", "content": (
            f"An application-owned observation action ({call.name}) was interrupted; "
            "its outcome is unknown. It may have completed or incurred charges. "
            "No result from that action is available. This diagnostic is not evidence. "
            "Its attempted action and budget charge are preserved; do not replay it. "
            "Replan from completed observations; any new action requires normal checks."
        )})
        self.run.tool_checkpoint = {"messages": closed,
                                "state": copy.deepcopy(boundary["state"]),
                                "repair_permit": self.run.repair_permit}
        return True
