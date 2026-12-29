"""Checking and collecting the events of one streamed model response."""

import re

from filemem.errors import FileMemError
from filemem.harness.contracts import ModelUsage, ToolCall, ToolCalls

_MAX_TEXT_CHARS = 32000
_MAX_ARGUMENT_CHARS = 16000
_MAX_CALLS = 4


def _refuse(message):
    raise FileMemError(message, "provider_error", 1)


class ModelResponse:
    """Checking and collecting the events of one streamed model response.

    A response holds text or one batch of tool calls, not text after calls.
    Nothing from it takes effect until the whole response has arrived.
    """

    def __init__(self, used_call_ids, *, allows_tools):
        self._used_call_ids = used_call_ids
        self._allows_tools = allows_tools
        self._characters = 0
        self.text = []
        self.calls = None
        self.usage = None
        self.call_ids = set()
        self.received_calls = []

    def add(self, event):
        if isinstance(event, str):
            self._characters += len(event)
            self.text.append(event)
            if self._characters > _MAX_TEXT_CHARS or self.calls is not None:
                _refuse("Invalid or oversized agent turn.")
        elif isinstance(event, ToolCalls):
            self._add_calls(event)
        elif isinstance(event, ModelUsage):
            self.usage = {
                "prompt_tokens": event.prompt_tokens,
                "completion_tokens": event.completion_tokens,
                "total_tokens": event.total_tokens,
                "cached_prompt_tokens": event.cached_prompt_tokens,
            }
        else:
            _refuse("Unsupported agent model event.")

    def _add_calls(self, event):
        # Kept for the content trace even when the batch is refused.
        self.received_calls.extend(
            {"id": call.id, "name": call.name, "arguments": call.arguments} for call in event.calls)
        if not self._allows_tools:
            raise FileMemError(
                "Tools are disabled in the model-step budget's finalization reserve; answer withheld.",
                "budget_exhausted",
                1,
            )
        if self.calls is not None or not 1 <= len(event.calls) <= _MAX_CALLS:
            _refuse("Invalid tool-call batch.")
        for call in event.calls:
            if not self._is_valid(call):
                _refuse("Invalid or reused tool call ID.")
            self.call_ids.add(call.id)
        self.calls = event

    def _is_valid(self, call):
        return (
            isinstance(call, ToolCall)
            and isinstance(call.id, str)
            and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", call.id)
            and call.id not in self._used_call_ids and call.id not in self.call_ids
            and isinstance(call.name, str)
            and re.fullmatch(r"[A-Za-z0-9_]{1,64}", call.name)
            and isinstance(call.arguments, str)
            and len(call.arguments) <= _MAX_ARGUMENT_CHARS
        )
