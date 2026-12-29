"""Explicit text-request limits; conservative byte proxy, never a tokenizer claim."""

import json

from filemem.errors import FileMemError

WINDOW = "models.answering.context_window_tokens"
OUTPUT = "models.answering.max_output_tokens"
DEFAULTS = {WINDOW: 0, OUTPUT: 0}


def setting(key, value):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    lower, upper = (4096, 2097152) if key == WINDOW else (128, 32768)
    if type(value) is not int or (value != 0 and not lower <= value <= upper):
        raise FileMemError(f"{key} must be 0 or an integer from {lower} to {upper}.")
    return value


def validate(settings):
    window = setting(WINDOW, settings.get(WINDOW, 0))
    output = setting(OUTPUT, settings.get(OUTPUT, 0))
    if window and not 0 < output < window:
        raise FileMemError("Set a positive max_output_tokens below context_window_tokens before enabling the context guard.")
    return window, output


def measure(settings, messages, tools):
    window, output = validate(settings)
    size = len(json.dumps(messages, ensure_ascii=False).encode())
    if tools is not None:
        size += len(json.dumps(tools, ensure_ascii=False).encode())
    if settings.get("_response_format") is not None:
        size += len(json.dumps(settings["_response_format"], ensure_ascii=False).encode())
    return {"estimator": "utf8_bytes_plus_1024", "exact": False,
            "estimated_input_tokens": size + 1024,
            "reserved_output_tokens": output, "context_window_tokens": window,
            "fits": not window or size + 1024 + output <= window}


def fits(settings, messages, tools):
    return not settings.get(WINDOW, 0) or measure(settings, messages, tools)["fits"]


def enforce(settings, messages, tools):
    budget = measure(settings, messages, tools)
    if not budget["fits"]:
        raise FileMemError("Configured context budget exceeded by conservative byte estimate plus output reservation. Narrow the request or verify the server's context setting; no model call sent.",
                         "budget_exhausted", 1, details=budget)
    return budget


def output_options(settings, messages, tools):
    window, output = validate(settings)
    if window:
        enforce(settings, messages, tools)
    return {"max_tokens": output} if output else {}
