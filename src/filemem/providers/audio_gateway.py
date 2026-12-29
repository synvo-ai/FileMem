"""Controlled multipart ASR transport; no retries, redirects or source-path uploads."""

import http.client
import json
import time
from urllib.parse import urlsplit
import uuid

from filemem.errors import FileMemError
from filemem.providers.credentials import Credentials
from filemem.providers.runtime import ModelGateway, validate_endpoint, completion_deadline


class AudioGateway:
    def __init__(self, credentials=None):
        self.credentials = credentials or Credentials()

    def transcribe(self, settings, wav, authorize_send, check, usage=None):
        if len(wav) > 16000 * 30 * 2 + 44 or not wav.startswith(b"RIFF"):
            raise FileMemError("ASR clip exceeds its WAV upload limit.", "parser_audio_limit", 1)
        model = settings["models.asr.model"]
        if not model:
            raise FileMemError("Configure models.asr.model first.", "parser_audio_setup", 6)
        endpoint = urlsplit(validate_endpoint(settings["models.asr.base_url"]))
        boundary = "filemem-" + uuid.uuid4().hex
        fields = []
        for name, value in (("model", model), ("response_format", "json")):
            fields.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
        fields.extend([
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode(),
            wav, f"\r\n--{boundary}--\r\n".encode(),
        ])
        body = b"".join(fields)
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json", "Content-Length": str(len(body))}
        headers.update(self.credentials.headers(
            settings["models.asr.base_url"], settings["models.asr.api_key_env"], "parser_audio_setup", 6))
        connection_type = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
        request_timeout = max(.001, min(60, float(settings.get("_media_request_timeout", 60))))
        connection = connection_type(endpoint.hostname, endpoint.port, timeout=min(15, request_timeout))
        deadline = time.monotonic() + request_timeout
        try:
            with completion_deadline(connection, request_timeout) as transport_check:
                # Initial check cannot mark a billable call: no HTTP bytes sent yet.
                with authorize_send(False):
                    pass
                connection.connect()
                connection.auto_open = 0
                transport_check()
                check()
                with authorize_send(True):
                    connection.putrequest("POST", endpoint.path.rstrip("/") + "/audio/transcriptions")
                    for name, value in headers.items():
                        connection.putheader(name, value)
                    connection.endheaders()
                # Bound locked writes; revocation stops later blocks, not bytes already sent.
                for offset in range(0, len(body), 65536):
                    transport_check()
                    check()
                    if time.monotonic() >= deadline:
                        raise TimeoutError()
                    with authorize_send(False):
                        connection.send(body[offset:offset + 65536])
                response = connection.getresponse()
                if response.status != 200:
                    raise FileMemError(f"ASR endpoint returned HTTP {response.status}; body withheld. No automatic retry; reindexing may duplicate charges.", "parser_asr_provider", 1)
                if response.getheader("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                    raise ValueError()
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
                    if len(payload) > 128 * 1024:
                        raise ValueError()
                value = json.loads(payload)
                if usage is not None and isinstance(value, dict):
                    reported = ModelGateway._model_usage(value.get("usage"))
                    if reported is not None:
                        usage.update({key: count for key, count in vars(reported).items() if count is not None})
                text = value.get("text") if isinstance(value, dict) else None
                if not isinstance(text, str) or "\x00" in text or len(text.encode("utf-8")) > 32768:
                    raise ValueError()
                transport_check()
                check()
                return text
        except FileMemError:
            raise
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise FileMemError("ASR request failed or returned invalid output; details withheld. No automatic retry; reindexing may duplicate charges.", "parser_asr_provider", 1) from exc
        finally:
            connection.close()
