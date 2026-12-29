"""Controlled VLM transport for image observations; no retries or redirects.

One bounded request per call. The image is sent only as an inline data URL or to
the explicitly configured vision endpoint; no source path or URL is disclosed.
"""

import base64
import http.client
import importlib.util
import json
import math
import time
from urllib.parse import urlsplit

from filemem.errors import FileMemError
from filemem.providers.credentials import Credentials
from filemem.providers.reasoning import vision_request_options as reasoning_request_options
from filemem.providers.runtime import ModelGateway, validate_endpoint, completion_deadline, _response_format_options

MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_RESPONSE_BYTES = 256 * 1024
MAX_TEXT_CHARS = 32768
MAX_BLOCKS = 200
# Multiframe captions can consume substantial reasoning output before the
# provider emits visible text. A 2,048-token cap has produced empty responses
# for valid eight-frame requests, which the portable runner then cannot use.
VISION_MAX_OUTPUT_TOKENS = 4096
REQUEST_TIMEOUT = 300


def output_token_limit(settings):
    """Managed chat ceiling; trusted stages may only lower it."""
    limit = settings.get("models.vision.max_output_tokens", VISION_MAX_OUTPUT_TOKENS)
    if type(limit) is not int or not 128 <= limit <= 8192:
        raise FileMemError("Vision output tokens must be an integer from 128 to 8192.",
                         "parser_vision_setup", 6)
    requested = settings.get("_vision_max_output_tokens", limit)
    if type(requested) is not int or not 128 <= requested <= limit:
        raise FileMemError("A vision stage cannot exceed the configured output ceiling.",
                         "parser_vision_setup", 6)
    return requested


def sampling_options(settings):
    """Explicit chat sampling only; never infer a provider capability."""
    mode = settings.get("models.vision.sampling_mode", "provider_default")
    if mode not in ("provider_default", "greedy"):
        raise FileMemError("Invalid vision sampling mode.", "parser_vision_setup", 6)
    if mode == "greedy":
        if settings.get("models.vision.backend") == "mineru":
            raise FileMemError("MinerU does not support chat sampling settings.", "parser_vision_setup", 6)
        return {"temperature": 0}
    return {}


def image_request_profile(settings, prompt):
    """Content-free cache request identity; never includes credentials."""
    import hashlib
    backend = settings.get("models.vision.backend", "off")
    prefix = "models.answering" if backend == "main" else "models.vision"
    return {
        "contract": "image-request:v3", "backend": backend,
        "endpoint": settings.get(prefix + ".base_url"),
        "model": settings.get(prefix + ".model"),
        "reasoning": reasoning_request_options(settings) if backend == "main" else {},
        "sampling": sampling_options(settings),
        "response_format": _response_format_options(settings, None),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "max_tokens": output_token_limit(settings) if backend != "mineru" else None,
    }


def _remaining_timeout(settings, check):
    check()
    timeout = settings.get("models.vision.timeout_sec", REQUEST_TIMEOUT)
    deadline = settings.get("_vision_deadline")
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FileMemError("Image parent time budget exhausted.", "budget_exhausted", 1)
        timeout = min(timeout, remaining)
    return timeout


def response_text(value) -> str:
    """Extract the assistant text from an OpenAI-compatible response object.

    Tolerates common provider shapes (typed content parts, missing message) and
    raises ``ValueError`` for anything unusable so the caller can fail one image
    safely instead of crashing the indexing job.
    """
    if not isinstance(value, dict):
        raise ValueError("Vision response is not an object.")
    choices = value.get("choices")
    message = None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    text = content
    if not isinstance(text, str) or "\x00" in text or len(text) > MAX_TEXT_CHARS:
        raise ValueError("Vision response has no usable text.")
    if not text.strip():
        raise ValueError("Vision response text is empty.")
    return text.strip()


def vision_active(settings: dict) -> bool:
    """Whether a vision backend is selected and usable for the main model."""
    backend = settings.get("models.vision.backend", "off")
    if backend == "off":
        return False
    if backend == "main" and not settings.get("models.answering.vision", False):
        return False
    return True


def layout_model_active(settings: dict) -> bool:
    """Whether PDF pages can be sent to a MinerU layout model.

    An ``api`` backend names a chat model at the same address, not MinerU.
    """
    return (bool(settings.get("models.vision.base_url"))
            and settings.get("models.vision.backend") != "api"
            and importlib.util.find_spec("mineru_vl_utils") is not None)


def normalize_bbox(value):
    """Keep only finite normalized xyxy boxes from a visual extractor."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        box = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if (
        any(not math.isfinite(item) or not 0.0 <= item <= 1.0 for item in box)
        or box[0] > box[2]
        or box[1] > box[3]
    ):
        return None
    return box


def normalize_region(value):
    """Validate one requested normalized crop region (x0, y0, x1, y1)."""
    return normalize_bbox(value)


class VisionGateway:
    def __init__(self, credentials=None):
        self.credentials = credentials or Credentials()

    def describe_many(self, settings, images, media_type, prompt, authorize_send, check, usage=None):
        """Send an explicitly capability-gated ordered multi-image request."""
        backend = settings.get("models.vision.backend", "off")
        if backend != "main" or not settings.get("models.answering.vision", False):
            raise FileMemError(
                "Multi-image perception requires the enabled main vision backend.",
                "parser_vision_setup", 6,
            )
        if not isinstance(images, (list, tuple)) or not 0 < len(images) <= 8:
            raise FileMemError("Ordered image perception accepts one to eight images.", "parser_vision_limit", 1)
        if sum(len(item) for item in images) > MAX_UPLOAD_BYTES:
            raise FileMemError("Combined images exceed the vision upload limit.", "parser_vision_limit", 1)
        try:
            model = settings["models.answering.model"]
            base_url = settings["models.answering.base_url"]
            if not model or not base_url:
                raise FileMemError("Configure the answering vision model and endpoint first.", "parser_vision_setup", 6)
            return self._chat(
                base_url, model, settings["models.answering.api_key_env"],
                list(images), media_type, prompt, authorize_send, check, usage,
                reasoning=reasoning_request_options(settings),
                timeout_sec=settings.get("models.vision.timeout_sec", REQUEST_TIMEOUT),
                response_format=_response_format_options(settings, None),
                parent_deadline=settings.get("_vision_deadline"),
                sampling=sampling_options(settings),
                max_output_tokens=output_token_limit(settings),
            ), ()
        except FileMemError:
            raise
        except Exception as exc:
            raise FileMemError(
                "Multi-image vision request failed or returned invalid output; details withheld. "
                "No automatic retry; reindexing may duplicate charges.",
                "parser_vision_provider", 1,
            ) from exc

    def describe(self, settings, data, media_type, prompt, authorize_send, check, usage=None):
        backend = settings.get("models.vision.backend", "off")
        if backend == "off" or (backend == "main" and not settings.get("models.answering.vision", False)):
            raise FileMemError(
                "Vision processing is off; configure models.vision.backend.",
                "parser_vision_disabled",
                6,
            )
        try:
            if backend == "mineru":
                sampling_options(settings)
                if settings.get("_response_format") is not None:
                    raise FileMemError("MinerU does not support a chat JSON schema.", "parser_vision_setup", 6)
                return self._mineru(settings, data, authorize_send, check)
            if backend == "main":
                base_url = settings["models.answering.base_url"]
                model = settings["models.answering.model"]
                key_env = settings["models.answering.api_key_env"]
            else:
                base_url = settings["models.vision.base_url"]
                model = settings["models.vision.model"]
                key_env = settings["models.vision.api_key_env"]
            if not model:
                raise FileMemError("Configure a vision model first.", "parser_vision_setup", 6)
            if not base_url:
                raise FileMemError("Configure a vision endpoint first.", "parser_vision_setup", 6)
            text = self._chat(
                base_url, model, key_env, data, media_type, prompt, authorize_send,
                check, usage,
                reasoning=(reasoning_request_options(settings) if backend == "main" else {}),
                timeout_sec=settings.get("models.vision.timeout_sec", REQUEST_TIMEOUT),
                response_format=_response_format_options(settings, None),
                parent_deadline=settings.get("_vision_deadline"),
                sampling=sampling_options(settings),
                max_output_tokens=output_token_limit(settings),
            )
        except FileMemError:
            raise
        except Exception as exc:
            # A malformed settings/provider combination must fail as one file,
            # never crash the whole indexing job.
            raise FileMemError(
                "Vision request failed or returned invalid output; details withheld. "
                "No automatic retry; reindexing may duplicate charges.",
                "parser_vision_provider",
                1,
            ) from exc
        # The caller stores the description as its own caption segment.
        return text, ()

    def _chat(
        self, base_url, model, key_env, data, media_type, prompt,
        authorize_send, check, usage=None, reasoning=None,
        timeout_sec=REQUEST_TIMEOUT, response_format=None, parent_deadline=None, sampling=None,
        max_output_tokens=VISION_MAX_OUTPUT_TOKENS,
    ):
        if len(data) > MAX_UPLOAD_BYTES:
            raise FileMemError("Image exceeds the vision upload limit.", "parser_vision_limit", 1)
        endpoint = urlsplit(validate_endpoint(base_url))
        image_data = data if isinstance(data, (list, tuple)) else [data]
        encoded_images = [base64.b64encode(item).decode("ascii") for item in image_data]
        image_blocks = [
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}}
            for encoded in encoded_images
        ]
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}, *image_blocks],
            }
        ]
        body = json.dumps({
            "model": model, "messages": messages, "stream": False,
            "max_tokens": max_output_tokens,
            **(reasoning or {}),
            **(response_format or {}),
            **(sampling or {}),
        }).encode()
        headers = {"Content-Type": "application/json"}
        headers.update(self.credentials.headers(base_url, key_env, "parser_vision_setup", 6))
        connection_type = (
            http.client.HTTPSConnection
            if endpoint.scheme == "https"
            else http.client.HTTPConnection
        )
        # Encoding and credential preparation consume the same parent budget.
        check()
        if parent_deadline is not None:
            remaining = parent_deadline - time.monotonic()
            if remaining <= 0:
                raise FileMemError("Image parent time budget exhausted.", "budget_exhausted", 1)
            timeout_sec = min(timeout_sec, remaining)
        timeout_sec = max(.001, float(timeout_sec))
        connection = connection_type(endpoint.hostname, endpoint.port, timeout=timeout_sec)
        deadline = time.monotonic() + timeout_sec
        try:
            with completion_deadline(connection, timeout_sec) as transport_check:
                # Initial check cannot mark a billable call: no HTTP bytes sent yet.
                with authorize_send(False):
                    pass
                connection.connect()
                connection.auto_open = 0
                transport_check()
                check()
                with authorize_send(True):
                    connection.request(
                        "POST",
                        endpoint.path.rstrip("/") + "/chat/completions",
                        body=body,
                        headers=headers,
                    )
                response = connection.getresponse()
                if response.status != 200:
                    raise FileMemError(
                        f"Vision endpoint returned HTTP {response.status}; body withheld. "
                        "No automatic retry; reindexing may duplicate charges.",
                        "parser_vision_provider",
                        1,
                    )
                payload = bytearray()
                while True:
                    transport_check()
                    check()
                    if time.monotonic() >= deadline:
                        raise TimeoutError()
                    block = response.read1(16384)
                    if not block:
                        break
                    payload.extend(block)
                    if len(payload) > MAX_RESPONSE_BYTES:
                        raise ValueError()
                value = json.loads(payload)
                if not isinstance(value, dict):
                    raise ValueError()
                if usage is not None:
                    reported = ModelGateway._model_usage(value.get("usage"))
                    if reported is not None:
                        usage.update({key: count for key, count in vars(reported).items() if count is not None})
                choices = value.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
                finish = choice.get("finish_reason")
                # Retain only known, content-free termination diagnostics.
                safe_finish = finish if finish in ("stop", "length", "content_filter", "tool_calls", "function_call") else None
                if usage is not None and safe_finish is not None:
                    usage["finish_reason"] = safe_finish
                if finish in {"length", "content_filter"}:
                    raise FileMemError(
                        "Vision output was truncated or filtered; observation withheld. No automatic retry.",
                        "parser_vision_provider", 1,
                        details={"failure_kind": "truncated" if finish == "length" else "filtered",
                                 "finish_reason": finish},
                    )
                try:
                    return response_text(value)
                except ValueError as exc:
                    raise FileMemError(
                        "Vision response has no usable visible text. No automatic retry.",
                        "parser_vision_provider", 1,
                        details={"failure_kind": "no_content", "finish_reason": safe_finish},
                    ) from exc
        except FileMemError:
            raise
        except Exception as exc:
            raise FileMemError(
                "Vision request failed or returned invalid output; details withheld. "
                "No automatic retry; reindexing may duplicate charges.",
                "parser_vision_provider",
                1,
            ) from exc
        finally:
            connection.close()

    def _mineru(self, settings, data, authorize_send, check):
        server_url = settings["models.vision.base_url"]
        if not server_url:
            raise FileMemError("Configure a MinerU vision endpoint first.", "parser_vision_setup", 6)
        try:
            import io

            from PIL import Image
            from portable_file_parser.tools.mineru_runtime import extract
            import mineru_vl_utils  # optional dependency check before a send
        except ImportError as exc:
            raise FileMemError(
                "MinerU vision support is not installed; install the vision extra.",
                "parser_vision_setup",
                6,
            ) from exc
        endpoint = validate_endpoint(server_url)
        with authorize_send(False):
            pass
        check()
        try:
            with Image.open(io.BytesIO(data)) as image:
                blocks = extract(
                    image, server_url=endpoint, model_name=settings.get("models.vision.model"),
                    timeout=_remaining_timeout(settings, check),
                    check=check, authorize_send=authorize_send,
                )
        except FileMemError:
            raise
        except TimeoutError as exc:
            raise FileMemError(
                "MinerU operation timed out before extraction completed. No automatic retry.",
                "parser_vision_provider", 1, details={"failure_kind": "timeout"},
            ) from exc
        except Exception as exc:
            from portable_file_parser.tools.mineru_runtime import failure_details
            raise FileMemError(
                "MinerU vision request failed or returned invalid output. "
                "No automatic retry; reindexing may duplicate charges.",
                "parser_vision_provider",
                1,
                details=failure_details(exc),
            ) from exc
        segments = []
        total = 0
        try:
            from itertools import islice

            for index, block in enumerate(islice(blocks, MAX_BLOCKS)):
                content = getattr(block, "content", None)
                if not isinstance(content, str) or not content.strip():
                    continue
                content = content.strip()
                if total + len(content) > MAX_TEXT_CHARS:
                    break
                total += len(content)
                segment = {"locator": f"image:block:{index}", "text": content}
                bbox = normalize_bbox(getattr(block, "bbox", None))
                if bbox is not None:
                    segment["bbox"] = bbox
                block_type = getattr(block, "type", None)
                if isinstance(block_type, str) and block_type.strip() and len(block_type) <= 40:
                    segment["block_type"] = block_type.strip()
                segments.append(segment)
        except FileMemError:
            raise
        except Exception as exc:
            raise FileMemError(
                "MinerU vision request returned invalid output. "
                "No automatic retry; reindexing may duplicate charges.",
                "parser_vision_provider",
                1,
            ) from exc
        # Blocks already carry their own locators; the caller stores them directly.
        return "", tuple(segments)
