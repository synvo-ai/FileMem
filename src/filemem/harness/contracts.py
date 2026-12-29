from dataclasses import dataclass
from typing import Iterator, Protocol


# Cursor shape only; authorization and cursor scope stay application-owned.
VIDEO_MEMORY_CURSOR_PATTERN = (
    r"vm1\.([a-f0-9]{64})\.([a-f0-9]{64})\."
    r"(0x[0-9a-f]+\.[0-9a-f]+p[+-][0-9]{1,4})\.([a-f0-9]{64})"
)

# Shared deterministic map_extract projection schema, without application imports.
SET_PROJECTION_FIELDS = (
    "source_id", "path", "kind", "locator", "extension", "status",
    "level", "size_bytes", "modified_ns", "source_created_at",
    "source_modified_at", "source_metadata_source", "duration_seconds", "numeric_values", "email_values",
    "date_values", "summary", "start", "end", "entity_values", "label_values",
    "native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows", "audio_regions",
    "video_tracks", "taken_at", "taken_at_source", "width", "height", "directory",
)


def definition(name, description, properties, required):
    """Build one provider-neutral function schema for a model-facing tool."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def wire(self):
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class ToolCalls:
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True)
class ModelUsage:
    """Provider-reported aggregate token counts for one completed request."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_prompt_tokens: int | None = None


@dataclass(frozen=True)
class ModelFinalization:
    """Discard an unfinished answering draft and enter the existing reserve."""

    reason: str = "Exploration time ended; using the finalization reserve."


@dataclass(frozen=True)
class ModelRetry:
    retry: int
    delay: float
    phase: str = "backoff"
    reason: str = ""

    @property
    def message(self):
        if self.phase == "requesting":
            return f"Model retry {self.retry}/3 · waiting for provider response"
        return (
            f"Model request interrupted; retry {self.retry}/3 in {self.delay:g}s. "
            "Duplicate provider charges are possible."
        )

    def progress(self):
        return {
            "type": "progress", "message": self.message,
            "warning": self.phase == "backoff", "retry": self.retry,
            "retry_limit": 3, "retry_phase": self.phase, "reason": self.reason,
        }


class RunServices(Protocol):
    citation_repair_prompt: str
    content_lookup_prompt: str
    fidelity_escalation_prompt: str
    no_progress_prompt: str

    def check(self) -> None: ...
    def budget_status(self) -> dict: ...
    def model_turn(self, messages: list[dict]) -> Iterator[str | ToolCalls | ModelRetry | ModelFinalization]: ...
    def execute(self, call: ToolCall) -> dict: ...
    def validate_answer(self, answer: str) -> None: ...
    def task_review_prompt(self, answer: str) -> str: ...
    def finish_planning_incomplete(self) -> None: ...

    # Optional for legacy/injected services; the builtin runner feature-detects
    # this hook. It supplies loop state, never persistence or approval authority.
    def checkpoint_loop(self, messages: list[dict], state: dict) -> None: ...

    def checkpoint_tools(self, messages: list[dict], state: dict,
                         pending: tuple[ToolCall, ...], replan: bool) -> None: ...


class AgentStrategy(Protocol):
    def run(self, messages: list[dict], services: RunServices) -> Iterator[dict]: ...
