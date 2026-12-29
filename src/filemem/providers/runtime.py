"""Bounded provider transport for text and native tool-call turns; no tool execution."""

import http.client
import json
import re
import socket
import threading
import time
from contextlib import contextmanager
from urllib.parse import urlsplit

from filemem.errors import FileMemError
from filemem.providers.credentials import Credentials
from filemem.providers.reasoning import request_options
from filemem.providers.request_budget import output_options
from filemem.harness.contracts import ModelUsage, ToolCall, ToolCalls


@contextmanager
def completion_deadline(connection, seconds):
    """Interrupt stalled/drip-fed completion I/O, not just socket inactivity."""
    expired = threading.Event()
    end = time.monotonic() + seconds
    active_socket = None

    def interrupt():
        expired.set()
        current = active_socket or getattr(connection, "sock", None)
        if current is not None:
            try:
                current.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def check():
        nonlocal active_socket
        active_socket = getattr(connection, "sock", None) or active_socket
        remaining = end - time.monotonic()
        if expired.is_set() or remaining <= 0:
            raise TimeoutError("Completion deadline reached")
        connection.timeout = remaining
        if active_socket is not None:
            active_socket.settimeout(remaining)

    timer = threading.Timer(seconds, interrupt)
    timer.daemon = True
    timer.start()
    try:
        yield check
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if expired.is_set():
            raise TimeoutError("Completion deadline reached") from exc
        raise
    finally:
        timer.cancel()


def validate_endpoint(value: str) -> str:
    parsed = urlsplit(value)
    local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    try:
        port = parsed.port
    except ValueError as exc:
        raise FileMemError("Invalid model endpoint port.") from exc
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.scheme not in {"http", "https"}
        or (not local and parsed.scheme != "https")
        or port == 0
    ):
        raise FileMemError(
            "Use a loopback HTTP URL or an HTTPS URL, without credentials/query/fragment."
        )
    return value.rstrip("/")


def is_local(value: str) -> bool:
    return urlsplit(value).hostname in {"127.0.0.1", "localhost", "::1"}


def failure_message(error, fallback):
    """Classify without echoing exception text, URLs, credentials or response bodies."""
    if isinstance(error, TimeoutError):
        return "Model request timed out while connecting or waiting for the provider."
    if isinstance(error, ConnectionRefusedError):
        return "Model connection refused; check that the configured endpoint is running."
    if isinstance(error, (ConnectionError, http.client.RemoteDisconnected)):
        return "Model connection interrupted before the response completed."
    return fallback


def _response_format_options(settings, tools):
    """Trusted per-request JSON schema, never a managed/user setting or fallback."""
    value = settings.get("_response_format")
    if value is None:
        return {}
    if tools is not None or not isinstance(value, dict) or set(value) != {"type", "json_schema"}:
        raise FileMemError("Structured completion requires a JSON schema without tools.")
    spec = value.get("json_schema")
    if (value.get("type") != "json_schema" or not isinstance(spec, dict)
            or set(spec) != {"name", "strict", "schema"}
            or not isinstance(spec["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", spec["name"])
            or spec["strict"] is not True or not isinstance(spec["schema"], dict)):
        raise FileMemError("Invalid structured completion contract.")
    try:
        encoded = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise FileMemError("Invalid structured completion contract.") from exc
    if len(encoded) > 16384:
        raise FileMemError("Structured completion contract exceeds its bound.")
    return {"response_format": json.loads(encoded)}


def _answering_temperature(settings):
    """Owner-configured answering temperature; provider_default sends none."""
    value = settings.get("models.answering.temperature", "provider_default")
    if value == "provider_default":
        return {}
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
        raise FileMemError("Answering temperature must be provider_default or a number from 0 to 2.")
    return {"temperature": float(value)}


def _text_sampling_options(settings, tools):
    """Trusted bounded text-evaluator option, separate from vision settings.

    The internal greedy mode (reviewers, evaluator judges) overrides the
    owner's answering temperature; otherwise that temperature applies."""
    mode = settings.get("_text_sampling_mode", "provider_default")
    if mode == "provider_default":
        return _answering_temperature(settings)
    if mode != "greedy" or tools is not None:
        raise FileMemError("Text sampling requires greedy mode without tools.")
    return {"temperature": 0}


# An oversized answering response is a malformed model output: retryable within
# the existing bounded retry policy; the harness handles exhaustion.
OVERSIZED_ARGS = ("Model response exceeded 32,000 characters.", "provider_error", 1)
OVERSIZED_DETAILS = {"failure_kind": "oversized_model_response"}


class ModelGateway:
    def __init__(self, credentials=None):
        self.credentials = credentials or Credentials()

    @staticmethod
    def _model_usage(raw):
        if not isinstance(raw, dict):
            return None

        def count(value):
            return value if type(value) is int and 0 <= value <= 2**63 - 1 else None

        details = raw.get("prompt_tokens_details")
        cached = count(details.get("cached_tokens")) if isinstance(details, dict) else None
        usage = ModelUsage(
            prompt_tokens=count(raw.get("prompt_tokens")),
            completion_tokens=count(raw.get("completion_tokens")),
            total_tokens=count(raw.get("total_tokens")),
            cached_prompt_tokens=cached,
        )
        return usage if any(value is not None for value in vars(usage).values()) else None

    @staticmethod
    def _capture_completion_usage(settings, raw):
        sink = settings.get("_completion_usage_sink")
        usage = ModelGateway._model_usage(raw)
        if type(sink) is dict and usage is not None:
            sink.update(vars(usage))

    def verify(self, settings, prompt, authorize_send, check):
        """Run one bounded evidence-only support verification request.

        This operation is deliberately separate from ``turn``: it cannot emit
        tool calls or participate in the answering loop. The verifier response
        is a small JSON object so callers can fail closed on malformed or
        uncertain provider output.
        """
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 24000:
            raise FileMemError("Verification prompt is empty or oversized.", "invalid_input", 2)
        choice = self._completion(
            settings,
            [
                {
                    "role": "system",
                    "content": (
                        "You are an evidence support verifier. Return JSON only with "
                        "status exactly one of supported, unsupported, uncertain and "
                        "a short reason. Never add facts or call tools."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            authorize_send,
            tools=None,
            check=check,
        )
        message = choice.get("message") or {}
        if choice.get("finish_reason") not in (None, "stop"):
            raise FileMemError("Verifier did not finish normally.", "provider_error", 1)
        content = message.get("content")
        if not isinstance(content, str) or len(content) > 4000:
            raise FileMemError("Verifier returned no usable result.", "provider_error", 1)
        try:
            result = json.loads(content)
        except (TypeError, ValueError) as exc:
            raise FileMemError("Verifier returned malformed JSON.", "provider_error", 1) from exc
        if not isinstance(result, dict) or result.get("status") not in {
            "supported", "unsupported", "uncertain"
        }:
            raise FileMemError("Verifier returned an invalid status.", "provider_error", 1)
        reason = result.get("reason", "")
        if not isinstance(reason, str) or not 1 <= len(reason) <= 1000:
            raise FileMemError("Verifier returned an invalid reason.", "provider_error", 1)
        return {"status": result["status"], "reason": reason}

    def turn(self, settings, messages, tools, authorize_send, check):
        if settings.get("models.answering.stream", True):
            yield from self.stream(
                settings, messages, authorize_send, tools=tools, check=check
            )
            return
        choice = self._completion(settings, messages, authorize_send, tools, check)
        # Validate the complete batch before exposing either text or calls.
        try:
            finish = choice.get("finish_reason")
            if finish not in ("stop", "tool_calls"):
                raise FileMemError(
                    "Model did not finish normally.", "provider_error", 1,
                    retryable=finish is None,
                )
            message = choice["message"]
            text = message.get("content")
            if text is None:
                text = ""
            if not isinstance(text, str):
                raise ValueError("non-text content")
            if len(text) > 32000:
                raise FileMemError(*OVERSIZED_ARGS, retryable=True, details=OVERSIZED_DETAILS)
            calls = message.get("tool_calls")
            if calls is None:
                calls = []
            if not isinstance(calls, list):
                raise ValueError("invalid batch")
            if len(calls) > 4:
                raise FileMemError("Tool-call batch exceeded its limit.", "provider_error", 1)
            # Some OpenAI-compatible servers return a complete JSON tool_calls array with
            # finish_reason="stop". The transport is a complete response and
            # every call is still validated below; do not discard and retry a
            # completed call batch solely because that server used stop.
            if not calls and finish == "tool_calls":
                raise ValueError("tool_calls finish reason without calls")
            parsed = []
            for call in calls:
                if call.get("type") != "function":
                    raise ValueError("invalid tool type")
                identifier = call["id"]
                name = call["function"]["name"]
                arguments = call["function"]["arguments"]
                if (
                    not isinstance(identifier, str)
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identifier)
                    or not isinstance(name, str)
                    or not re.fullmatch(r"[A-Za-z0-9_]{1,64}", name)
                    or not isinstance(arguments, str)
                ):
                    raise ValueError("invalid tool identity or arguments")
                if len(arguments) > 16000:
                    raise FileMemError("Oversized tool call.", "provider_error", 1)
                parsed.append(ToolCall(identifier, name, arguments))
            if len({call.id for call in parsed}) != len(parsed):
                raise ValueError("duplicate tool IDs")
            if not parsed and not text.strip():
                raise ValueError("empty response")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise FileMemError(
                "Model returned a malformed tool-calling response; body withheld.",
                "provider_error", 1, retryable=True,
            ) from exc
        check()
        if text:
            yield text
        if parsed:
            yield ToolCalls(tuple(parsed))
        usage = self._model_usage(choice.get("_filemem_usage"))
        if usage is not None:
            yield usage

    def stream(
        self,
        settings: dict,
        messages: list[dict],
        authorize_send,
        tools=None,
        check=None,
    ):
        """Bounded Chat Completions SSE text deltas; no silent non-stream retry."""
        response_format = _response_format_options(settings, tools)
        limits = output_options(settings, messages, tools)
        endpoint = urlsplit(validate_endpoint(settings["models.answering.base_url"]))
        connection_type = (
            http.client.HTTPSConnection
            if endpoint.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connection_type(
            endpoint.hostname,
            endpoint.port,
            timeout=settings.get("_request_timeout", 60),
        )
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        headers.update(self.credentials.headers(
            settings["models.answering.base_url"], settings["models.answering.api_key_env"]))
        request_body = {
            "model": settings["models.answering.model"],
            "messages": messages,
            "stream": True,
            **limits,
            **request_options(settings),
            **response_format,
            **_text_sampling_options(settings, tools),
            **(
                {
                    "tools": tools,
                    "tool_choice": settings.get("_tool_choice", "auto"),
                    "parallel_tool_calls": bool(
                        settings.get("models.answering.parallel_tool_calls", False)
                    ),
                }
                if tools is not None
                else {}
            ),
        }
        if settings.get("models.answering.stream_usage", False):
            request_body["stream_options"] = {"include_usage": True}
        body = json.dumps(request_body).encode()
        try:
            # Check disclosure before even contacting the destination. DNS/TCP/TLS
            # can block, so establish the payload-free connection outside the
            # application policy lock, then reauthorize before sending any bytes.
            with authorize_send():
                pass
            connection.connect()
            connection.auto_open = 0  # Never reconnect implicitly under the lock.
            if check:
                check()
            with authorize_send():
                connection.request(
                    "POST",
                    endpoint.path.rstrip("/") + "/chat/completions",
                    body=body,
                    headers=headers,
                )
            response = connection.getresponse()
            if response.status != 200:
                raise FileMemError(
                    f"Streaming model endpoint returned HTTP {response.status}; provider body withheld."
                    + (" Check the API key: filemem key." if response.status in {401, 403} else "")
                    + (
                        " Check native tool-calling support and the server's tool parser; no single-pass fallback was sent."
                        if tools is not None and response.status == 400
                        else ""
                    ),
                    "provider_error",
                    1,
                    retryable=response.status in {408, 429, 500, 502, 503, 504},
                )
            if "text/event-stream" not in response.getheader("Content-Type", ""):
                raise FileMemError(
                    "Model endpoint did not return an SSE stream. Use a streaming-capable model/server; no fallback request was sent.",
                    "provider_error",
                    1,
                    retryable=True,
                )
            data, total, characters = [], 0, 0
            reasoning_characters = 0
            calls, finish = {}, None
            usage = None
            while True:
                if check:
                    check()
                raw = response.readline(65537)
                if check:
                    check()
                total += len(raw)
                if len(raw) > 65536 or total > 8 * 1024 * 1024:
                    raise FileMemError(
                        "Model stream exceeded its size limit.", "provider_error", 1
                    )
                if not raw:
                    raise FileMemError(
                        "Model stream ended before its completion marker; draft is incomplete.",
                        "provider_error",
                        1,
                        retryable=True,
                    )
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].lstrip(" "))
                    if sum(map(len, data)) > 65536:
                        raise FileMemError(
                            "Model event exceeded its size limit.", "provider_error", 1
                        )
                elif not line and data:
                    value, data = "\n".join(data), []
                    if value == "[DONE]":
                        if tools is not None and finish not in {"stop", "tool_calls"}:
                            raise FileMemError(
                                "Agent stream lacks a valid finish reason.",
                                "provider_error",
                                1,
                                retryable=True,
                            )
                        if calls:
                            if finish not in {"stop", "tool_calls"} or sorted(calls) != list(
                                range(len(calls))
                            ):
                                raise FileMemError(
                                    "Incomplete tool-call stream.", "provider_error", 1, retryable=True
                                )
                            parsed = []
                            for index in sorted(calls):
                                entry = calls[index]
                                if not re.fullmatch(
                                    r"[A-Za-z0-9_-]{1,128}", entry["id"]
                                ) or not re.fullmatch(
                                    r"[A-Za-z0-9_]{1,64}", entry["name"]
                                ):
                                    raise FileMemError(
                                        "Invalid tool identity.", "provider_error", 1, retryable=True
                                    )
                                parsed.append(ToolCall(**entry))
                            if len({c.id for c in parsed}) != len(parsed):
                                raise FileMemError(
                                    "Duplicate tool call IDs.", "provider_error", 1, retryable=True
                                )
                            yield ToolCalls(tuple(parsed))
                            normalized = self._model_usage(usage)
                            if normalized is not None:
                                yield normalized
                            return
                        if finish == "tool_calls" or not characters:
                            raise FileMemError(
                                "Model returned no text.", "provider_error", 1, retryable=True,
                                details={"stream_shape": {"finish_reason": finish,
                                                          "reasoning_chars": reasoning_characters}},
                            )
                        normalized = self._model_usage(usage)
                        if normalized is not None:
                            yield normalized
                        return
                    payload = json.loads(value)
                    if "error" in payload:
                        raise FileMemError(
                            "Provider reported a stream error; details withheld.",
                            "provider_error",
                            1,
                            retryable=True,
                        )
                    if payload.get("usage") is not None:
                        usage = payload["usage"]
                    choices = payload.get("choices", [])
                    if not choices:
                        continue  # Usage-only event.
                    choice = choices[0]
                    reason = choice.get("finish_reason")
                    delta_object = choice.get("delta", {})
                    if isinstance(delta_object, dict):
                        reasoning = delta_object.get("reasoning_content", delta_object.get("reasoning"))
                        if isinstance(reasoning, str):
                            reasoning_characters += len(reasoning)
                    if reason not in (
                        (None, "stop", "tool_calls")
                        if tools is not None
                        else (None, "stop")
                    ):
                        raise FileMemError(
                            "Provider did not finish normally; incomplete draft discarded.",
                            "provider_error",
                            1,
                            details={"stream_shape": {
                                "finish_reason": reason if reason in ("length", "content_filter") else "other",
                                "reasoning_chars": reasoning_characters,
                            }},
                        )
                    if reason is not None:
                        finish = reason
                    fragments = delta_object.get("tool_calls", [])
                    if fragments is None:
                        fragments = []
                    if fragments and tools is None:
                        raise FileMemError(
                            "Unexpected tool call in single-pass mode.",
                            "provider_error",
                            1,
                        )
                    if not isinstance(fragments, list):
                        raise FileMemError(
                            "Invalid tool-call batch.", "provider_error", 1, retryable=True
                        )
                    if len(fragments) > 4:
                        raise FileMemError("Tool-call batch exceeded its limit.", "provider_error", 1)
                    for fragment in fragments:
                        index = fragment.get("index")
                        if (
                            type(index) is not int
                            or not 0 <= index < 4
                            or fragment.get("type") not in (None, "function")
                        ):
                            raise FileMemError(
                                "Invalid tool-call fragment.", "provider_error", 1, retryable=True
                            )
                        entry = calls.setdefault(
                            index, {"id": "", "name": "", "arguments": ""}
                        )
                        function = fragment.get("function", {})
                        if function is None:
                            function = {}
                        for key, value_part, limit in (
                            ("id", fragment.get("id", ""), 128),
                            ("name", function.get("name", ""), 64),
                            ("arguments", function.get("arguments", ""), 16000),
                        ):
                            if value_part is None:
                                continue  # Optional fields are often null after the initial fragment.
                            if not isinstance(value_part, str):
                                raise FileMemError("Malformed tool call.", "provider_error", 1, retryable=True)
                            if len(entry[key]) + len(value_part) > limit:
                                raise FileMemError(
                                    "Oversized tool call.",
                                    "provider_error",
                                    1,
                                )
                            entry[key] += value_part
                    delta = delta_object.get("content")
                    if delta is None:
                        continue
                    if not isinstance(delta, str):
                        raise FileMemError(
                            "Unsupported non-text stream.", "provider_error", 1, retryable=True
                        )
                    characters += len(delta)
                    if characters > 32000:
                        raise FileMemError(
                            *OVERSIZED_ARGS, retryable=True, details=OVERSIZED_DETAILS
                        )
                    if delta:
                        yield delta
        except FileMemError:
            raise
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
        ) as exc:
            raise FileMemError(
                failure_message(exc, "Model stream failed or was malformed; draft discarded."),
                "provider_error",
                1,
                retryable=True,
            ) from exc
        finally:
            connection.close()

    def complete(self, settings: dict, messages: list[dict], authorize_send) -> str:
        choice = self._completion(settings, messages, authorize_send)
        self._capture_completion_usage(settings, choice.get("_filemem_usage"))
        if choice.get("finish_reason") in {"length", "content_filter"}:
            raise FileMemError("Model completion was truncated or filtered; answer withheld.", "provider_error", 1)
        result = choice["message"].get("content")
        if not isinstance(result, str) or not result.strip():
            raise FileMemError(
                "Model returned empty or non-text content.",
                "provider_error", 1, retryable=True,
            )
        if len(result) > 32000:
            raise FileMemError("Model response exceeded 32,000 characters.", "provider_error", 1)
        return result

    def _completion(self, settings, messages, authorize_send, tools=None, check=None):
        """One bounded JSON request; no SSE fallback or tool execution."""
        response_format = _response_format_options(settings, tools)
        sampling = _text_sampling_options(settings, tools)
        limits = output_options(settings, messages, tools)
        endpoint = urlsplit(validate_endpoint(settings["models.answering.base_url"]))
        connection_type = (
            http.client.HTTPSConnection
            if endpoint.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connection_type(endpoint.hostname, endpoint.port, timeout=settings.get("_request_timeout", 60))
        headers = {"Content-Type": "application/json"}
        headers.update(self.credentials.headers(
            settings["models.answering.base_url"], settings["models.answering.api_key_env"]))
        body = json.dumps(
            {
                "model": settings["models.answering.model"],
                "messages": messages,
                "stream": False,
                **limits,
                **request_options(settings),
                **response_format,
                **sampling,
                **({
                    "tools": tools,
                    "tool_choice": settings.get("_tool_choice", "auto"),
                    # This opts into provider multi-call responses only. FileMem
                    # still validates and executes each bounded call in order.
                    "parallel_tool_calls": bool(
                        settings.get("models.answering.parallel_tool_calls", False)
                    ),
                }
                   if tools is not None else {}),
            }
        ).encode()
        try:
            with completion_deadline(connection, settings.get("_request_timeout", 60)) as deadline_check:
                with authorize_send():
                    pass
                deadline_check()
                connection.connect()
                deadline_check()
                connection.auto_open = 0
                if check:
                    check()
                # Only the authorized HTTP send shares the policy lock, not connection
                # setup or model generation. Recheck after the unlocked handshake.
                with authorize_send():
                    deadline_check()
                    connection.request(
                        "POST",
                        endpoint.path.rstrip("/") + "/chat/completions",
                        body=body,
                        headers=headers,
                    )
                deadline_check()
                response = connection.getresponse()
                deadline_check()
                if check:
                    check()
                if response.status != 200:
                    raise FileMemError(
                        f"Model endpoint returned HTTP {response.status}; check the model name and the API key (filemem key). Provider body withheld.",
                        "provider_error",
                        1,
                        retryable=response.status in {408, 429, 500, 502, 503, 504},
                    )
                payload = response.read(1024 * 1024 + 1)
                deadline_check()
                if check:
                    check()
                if len(payload) > 1024 * 1024:
                    raise FileMemError("Model response exceeded 1 MiB.", "provider_error", 1)
                response_payload = json.loads(payload)
                if not isinstance(response_payload, dict):
                    raise ValueError("invalid completion envelope")
                self._capture_completion_usage(settings, response_payload.get("usage"))
                result = dict(response_payload["choices"][0])
                if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
                    raise ValueError("invalid completion")
                result["_filemem_usage"] = response_payload.get("usage")
                deadline_check()
                return result
        except FileMemError:
            raise
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as exc:
            raise FileMemError(
                failure_message(exc, "Model request failed or returned an unsupported response. Check endpoint, model, and daemon environment."),
                "provider_error",
                1,
                retryable=True,
            ) from exc
        finally:
            connection.close()
