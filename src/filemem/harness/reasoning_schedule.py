"""Opt-in request scheduling from existing turn constraints, never QA labels."""

from typing import Sequence

NAVIGATION_TOOLS = frozenset({
    "search", "search_catalog", "find", "ls", "read", "read_result", "grep",
})
PREFIX = "models.answering."


def request_settings(
    settings: dict, tools: Sequence[dict] | None, *, repairing: bool = False,
) -> tuple[dict, str]:
    """Use cheap thinking only when prose cannot be the final response.

    Auto-choice, final answers, unknown tools and corrective turns retain the
    owner's configured effort. This does not select tools, classify questions,
    add requests, or change authority/budgets. Provider support is explicit.
    """
    if settings.get(PREFIX + "reasoning_schedule", "fixed") != "adaptive":
        return settings, "fixed"
    if repairing:
        return settings, "correction"
    if settings.get(PREFIX + "reasoning_mode") != "chat_template":
        return settings, "unsupported_dialect"
    if settings.get(PREFIX + "reasoning_effort", "default") == "off":
        return settings, "explicit_off"
    choice = settings.get("_tool_choice", "auto")
    exposed = {
        tool.get("function", {}).get("name")
        for tool in (tools or []) if isinstance(tool, dict)
    }
    if isinstance(choice, dict):
        name = choice.get("function", {}).get("name")
        forced_navigation = name in exposed and name in NAVIGATION_TOOLS
    else:
        forced_navigation = (
            choice == "required" and bool(exposed) and exposed <= NAVIGATION_TOOLS
        )
    if not forced_navigation:
        return settings, "configured_decision"
    return {**settings, PREFIX + "reasoning_effort": "off"}, "constrained_navigation"
