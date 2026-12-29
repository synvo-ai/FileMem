"""Explicit provider reasoning dialects; no model-name guessing or auto probes."""

from filemem.errors import FileMemError

PREFIX = "models.answering."
DEFAULTS = {
    PREFIX + "reasoning_mode": "chat_template",
    PREFIX + "reasoning_levels": "low,medium,high",
    PREFIX + "reasoning_effort": "default",
    PREFIX + "reasoning_schedule": "fixed",
    PREFIX + "review_reasoning_effort": "off",
    "models.vision.reasoning_effort": "inherit",
}
VISION_EFFORT = "models.vision.reasoning_effort"


def options(settings):
    mode = settings.get(PREFIX + "reasoning_mode", "default")
    if mode == "default":
        return ["default"]
    if mode == "chat_template":
        return ["default", "off", "on"]
    if mode != "effort":
        raise FileMemError("Reasoning mode must be default, effort, or chat_template.")
    raw = settings.get(PREFIX + "reasoning_levels", "low,medium,high")
    levels = raw.split(",") if isinstance(raw, str) else []
    if (
        not levels
        or len(set(levels)) != len(levels)
        or any(
            level not in {"none", "minimal", "low", "medium", "high", "xhigh"}
            for level in levels
        )
    ):
        raise FileMemError(
            "Reasoning levels must be distinct comma-separated supported efforts: none,minimal,low,medium,high,xhigh."
        )
    return ["default", *levels]


def request_options(settings):
    schedule = settings.get(PREFIX + "reasoning_schedule", "fixed")
    if not isinstance(schedule, str) or schedule not in {"fixed", "adaptive"}:
        raise FileMemError("Reasoning schedule must be fixed or adaptive.")
    if schedule == "adaptive" and settings.get(PREFIX + "reasoning_mode") != "chat_template":
        raise FileMemError("Adaptive reasoning requires the explicitly configured chat_template dialect.")
    allowed = options(settings)
    review_effort = settings.get(PREFIX + "review_reasoning_effort", "inherit")
    if review_effort != "inherit" and review_effort not in allowed:
        raise FileMemError("Review reasoning effort must be inherit or an effort enabled for this provider profile.")
    vision_effort = settings.get(VISION_EFFORT, "inherit")
    if vision_effort != "inherit" and vision_effort not in allowed:
        raise FileMemError("Vision reasoning effort must be inherit or an effort enabled for this provider profile.")
    effort = settings.get(PREFIX + "reasoning_effort", "default")
    if effort not in allowed:
        raise FileMemError(
            "Reasoning effort is not enabled for this provider profile. Select default or a configured level."
        )
    if effort == "default":
        return {}
    if settings.get(PREFIX + "reasoning_mode") == "effort":
        return {"reasoning_effort": effort}
    return {"chat_template_kwargs": {"enable_thinking": effort == "on"}}


def review_request_settings(settings):
    """Explicit evidence-review override; no model-name/capability inference."""
    request_options(settings)
    selected = settings.get(PREFIX + "review_reasoning_effort", "inherit")
    if selected == "inherit":
        return settings
    return {**settings, PREFIX + "reasoning_effort": selected}


def vision_request_options(settings):
    """Reasoning fields for main-backend vision; explicit override, else answering's."""
    request_options(settings)
    selected = settings.get(VISION_EFFORT, "inherit")
    if selected == "inherit":
        return request_options(settings)
    return request_options({**settings, PREFIX + "reasoning_effort": selected})
