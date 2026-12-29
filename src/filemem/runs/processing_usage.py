"""Durable processing invocation telemetry; neither evidence nor replay authority."""

from contextlib import contextmanager, nullcontext
import hashlib
import io
import json
from pathlib import Path
import time
import uuid
import wave

from filemem.runs.action_costs import redacted_destination
from filemem.errors import FileMemError


_ATTEMPT_ID = "_filemem_processing_attempt_id"


def _count(value):
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


def processing_attempt(recorder, usage, **request):
    """Optional journal for standalone providers retaining plain recorder callbacks."""
    begin = getattr(recorder, "attempt", None)
    return begin(usage, **request) if callable(begin) else nullcontext()


class ProcessingUsage:
    def __init__(self, app, operation, source_id, path, settings, *, job_id=None, detail=None, source_paths=None):
        if operation not in {"vision", "asr"}:
            raise ValueError("Unsupported processing usage operation")
        self.app, self.operation, self.source_id = app, operation, source_id
        self.path = str(path) if path is not None else None
        self.source_paths = tuple(str(p) for p in source_paths) if source_paths is not None else (self.path,)
        self.settings, self.job_id, self.detail = dict(settings), job_id, dict(detail or {})
        backend = settings.get("models.asr.backend" if operation == "asr" else "models.vision.backend", "unknown")
        self.backend = backend
        prefix = "models.asr" if operation == "asr" else "models.answering" if backend == "main" else "models.vision"
        self.model = ("builtin.whisper-tiny" if operation == "asr" and backend == "builtin"
                      else settings.get(prefix + ".model"))
        self.destination = ("local" if operation == "asr" and backend == "builtin"
                            else redacted_destination(settings.get(prefix + ".base_url")))
        root = Path(__file__).parents[1]  # the filemem package
        assets = ("runs/processing_usage.py", "providers/vision_gateway.py", "providers/audio_gateway.py",
                  "ingestion/portable/media.py", "ingestion/speech/local_asr.py")
        self.producer_fingerprint = hashlib.sha256(json.dumps([
            [name, hashlib.sha256((root / name).read_bytes()).hexdigest()] for name in assets
        ], separators=(",", ":")).encode()).hexdigest()

    def _source_bindings(self):
        bindings = []
        for path in self.source_paths:
            row = self.app.store.db.execute("SELECT version FROM documents WHERE source_id=? AND path=?",
                                            (self.source_id, path)).fetchone()
            bindings.append({"source_id": self.source_id,
                             "path_sha256": hashlib.sha256((path or "").encode()).hexdigest(),
                             "source_version": row[0] if row is not None else None})
        return bindings

    def local_stage(self, purpose, detail=None):
        from filemem.runs.action_costs import record_local_stage
        return record_local_stage(self.app, purpose=purpose, settings=self.settings,
                                  source_id=self.source_id, path=self.path, job_id=self.job_id,
                                  detail={**self.detail, **(detail or {})})

    @contextmanager
    def attempt(self, usage, *, inputs, prompt="", settings=None):
        identifier = uuid.uuid4().hex
        request_settings = self.settings if settings is None else settings
        started, clock = time.time(), time.perf_counter()
        with self.app.lock, self.app.store.db:
            source_bindings = self._source_bindings()
            source_version = source_bindings[0]["source_version"] if source_bindings else None
            request = {"settings": {k: v for k, v in request_settings.items()
                                    if k.startswith(("models.", "ingestion.")) or k in {
                                        "_vision_max_output_tokens", "_response_format", "_media_request_timeout"}},
                       "inputs": [hashlib.sha256(data).hexdigest() for data in inputs],
                       "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                       "source_id": self.source_id, "source_version": source_version,
                       "source_bindings": source_bindings,
                       "path_sha256": hashlib.sha256((self.path or "").encode()).hexdigest(),
                       "producer_fingerprint": self.producer_fingerprint}
            detail = {**self.detail, "status": "pending", "stage": self.detail.get("stage", "processing"),
                      "accounting_role": "provider",
                      "metric": "processing_invocation_wall_ms", "granularity": "provider_invocation",
                      "internal_http_requests": None, "cached_prompt_tokens": None,
                      "source_version": source_version, "producer_fingerprint": self.producer_fingerprint,
                      "source_bindings": source_bindings,
                      "input_sha256": request["inputs"], "prompt_sha256": request["prompt_sha256"],
                      "request_fingerprint": hashlib.sha256(json.dumps(
                          request, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()}
            if self.operation == "asr":
                seconds = None
                try:
                    if len(inputs) == 1:
                        with wave.open(io.BytesIO(inputs[0]), "rb") as audio:
                            seconds = audio.getnframes() / audio.getframerate()
                except (wave.Error, EOFError, ValueError, ZeroDivisionError):
                    pass
                detail.update(attempted_audio_seconds=seconds, inference_audio_seconds=None,
                              audio_seconds=None, cache_hit=None, inference_performed=None)
            self.app.store.db.execute("INSERT INTO usage_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (identifier, self.source_id, self.job_id, self.path, self.operation, self.backend,
                 self.model, self.destination, started, 0, sum(map(len, inputs)), None,
                 None, None, None, json.dumps(detail)))
        usage[_ATTEMPT_ID] = identifier
        try:
            yield
            detail["status"] = "completed"
        except BaseException as exc:
            detail["status"] = exc.code if isinstance(exc, FileMemError) else "interrupted" if not isinstance(exc, Exception) else type(exc).__name__
            detail["error_type"] = type(exc).__name__
            raise
        finally:
            detail["cached_prompt_tokens"] = _count(usage.get("cached_prompt_tokens"))
            if self.operation == "asr":
                for key in ("cache_hit", "inference_performed"):
                    if type(usage.get(key)) is bool:
                        detail[key] = usage[key]
                if detail["cache_hit"] is True and detail["inference_performed"] is not True:
                    detail["inference_audio_seconds"] = 0
                elif detail["inference_performed"] is True:
                    detail["inference_audio_seconds"] = detail["attempted_audio_seconds"]
                detail["audio_seconds"] = detail["inference_audio_seconds"]
            with self.app.lock, self.app.store.db:
                self.app.store.db.execute(
                    "UPDATE usage_records SET duration_ms=?,prompt_tokens=?,completion_tokens=?,total_tokens=?,detail=? WHERE id=?",
                    ((time.perf_counter() - clock) * 1000, _count(usage.get("prompt_tokens")),
                     _count(usage.get("completion_tokens")), _count(usage.get("total_tokens")),
                     json.dumps(detail), identifier))

    def __call__(self, *, started_at, duration_ms, operation=None, request_bytes=None,
                 response_bytes=None, usage=None, detail=None):
        if operation is not None and operation != self.operation:
            raise ValueError("portable usage operation does not match its recorder")
        usage = usage or {}
        identifier = usage.get(_ATTEMPT_ID)
        if identifier is None:
            self.app._record_usage(source_id=self.source_id, job_id=self.job_id, path=self.path,
                operation=self.operation, backend=self.backend, model=self.model, destination=self.destination,
                started_at=started_at, duration_ms=duration_ms, request_bytes=request_bytes,
                response_bytes=response_bytes, prompt_tokens=_count(usage.get("prompt_tokens")),
                completion_tokens=_count(usage.get("completion_tokens")), total_tokens=_count(usage.get("total_tokens")),
                detail={**(detail or {}), **self.detail})
            return
        with self.app.lock, self.app.store.db:
            row = self.app.store.db.execute("SELECT * FROM usage_records WHERE id=?", (identifier,)).fetchone()
            if (row is None or row["operation"] != self.operation or row["source_id"] != self.source_id
                    or row["path"] != self.path):
                raise ValueError("Processing usage attempt identity mismatch")
            stored = json.loads(row["detail"])
            # Preserve committed request identity, real clock and outcome. Caller
            # telemetry enriches this invocation rather than adding a second bill.
            merged = {**(detail or {}), **self.detail, **stored}
            self.app.store.db.execute("UPDATE usage_records SET response_bytes=?,detail=? WHERE id=?",
                                      (response_bytes, json.dumps(merged), identifier))
