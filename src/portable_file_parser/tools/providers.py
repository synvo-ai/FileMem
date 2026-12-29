"""Configured model transports. No network discovery, default endpoints or retries."""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
from urllib.parse import urlsplit

from portable_file_parser.tools.contracts import ToolError


def endpoint_parts(endpoint):
    parsed = urlsplit(endpoint.base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ToolError("endpoint must be an HTTP(S) base URL without credentials/query/fragment")
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key_env:
        key = os.environ.get(endpoint.api_key_env)
        if not key:
            raise ToolError("endpoint API-key environment variable is unset")
        headers["Authorization"] = "Bearer " + key
    return parsed, headers


class Providers:
    """One reusable provider set per run; injectable in tests and applications."""
    def __init__(self, options):
        self.options = options
        self._mineru = self._asr = self._vad = None

    def chat(self, modality, prompt, images=(), audio=None, timeout=None):
        endpoint = self.options.audio if modality == "audio" else self.options.vision
        if endpoint is None or not endpoint.model:
            raise ToolError(f"configure a {modality} endpoint and model")
        parsed, headers = endpoint_parts(endpoint)
        content = [{"type": "text", "text": prompt}]
        for image in images:
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode()}})
        if audio is not None:
            content.append({"type": "input_audio", "input_audio": {"data": base64.b64encode(audio).decode(), "format": "wav"}})
        body = json.dumps({"model": endpoint.model, "messages": [{"role": "user", "content": content}], "stream": False,
                           "max_tokens": 2048}, ensure_ascii=False).encode()
        limits = self.options.limits
        if len(body) > limits.max_request_bytes:
            raise ToolError("model request byte budget exceeded")
        connection = (http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection)(
            parsed.hostname, parsed.port, timeout=timeout or limits.request_timeout_seconds)
        try:
            connection.request("POST", parsed.path.rstrip("/") + "/chat/completions", body=body, headers=headers)
            response = connection.getresponse()
            if response.status != 200:
                raise ToolError(f"model endpoint HTTP {response.status}; no retry")
            data = response.read(limits.max_response_bytes + 1)
            if len(data) > limits.max_response_bytes:
                raise ToolError("model response byte budget exceeded")
            value = json.loads(data)
            text = value["choices"][0]["message"]["content"]
            if isinstance(text, list):
                text = "\n".join(x.get("text", "") for x in text if isinstance(x, dict))
            if not isinstance(text, str) or not text.strip() or "\x00" in text:
                raise ToolError("model response contains no usable text")
            return {"text": text, "provenance": {"backend": "openai-compatible", "model": endpoint.model,
                    "modality": modality}, "usage": value.get("usage"), "request_bytes": len(body), "response_bytes": len(data)}
        finally:
            connection.close()

    def mineru(self, image, timeout=None):
        if self.options.mineru is None:
            raise ToolError("configure a MinerU endpoint")
        from PIL import Image
        from portable_file_parser.tools.mineru_runtime import extract
        endpoint = self.options.mineru
        _, headers = endpoint_parts(endpoint)
        if len(image) > self.options.limits.max_request_bytes:
            raise ToolError("MinerU image byte budget exceeded")
        with Image.open(io.BytesIO(image)) as page:
            blocks = extract(page, server_url=endpoint.base_url, model_name=endpoint.model or None,
                             headers=headers, timeout=timeout or self.options.limits.request_timeout_seconds,
                             max_concurrency=1)
        result = []
        from itertools import islice
        for block in islice(blocks, self.options.limits.max_blocks + 1):
            value = {k: getattr(block, k, None) for k in ("type", "content", "bbox", "angle")}
            result.append(value)
        return {"blocks": result, "provenance": {"backend": "mineru-vl-utils", "model": endpoint.model or "server-selected",
                "bbox_format": "normalized_xyxy", "internal_http_calls": "two_step_layout_plus_blocks"}}

    def vad(self, samples, check):
        if self._vad is None:
            from portable_file_parser.tools.local import SileroVAD
            self._vad = SileroVAD(self.options.model_dir)
        return {"segments": self._vad.detect(samples, self.options, check), "provenance": self._vad.provenance}

    def vad_stream(self, options=None):
        if self._vad is None:
            from portable_file_parser.tools.local import SileroVAD
            self._vad = SileroVAD(self.options.model_dir)
        return self._vad.stream(options or self.options)

    def transcribe(self, samples, check):
        if self._asr is None:
            from portable_file_parser.tools.local import WhisperASR
            self._asr = WhisperASR(self.options.model_dir, self.options.language)
        return {"text": self._asr.transcribe(samples, check), "provenance": self._asr.provenance}

    def close(self):
        # HTTP adapter versions differ in exposed synchronous lifecycle methods.
        if self._mineru is not None:
            close = getattr(self._mineru, "close", None)
            if close:
                close()
        self._mineru = self._asr = self._vad = None
