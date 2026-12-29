"""Application-owned durable model attempt telemetry, never replay authority."""

from contextlib import contextmanager
import hashlib
import json
import time
import uuid
from urllib.parse import urlsplit, urlunsplit

from filemem.errors import FileMemError


def redacted_destination(value):
    """Retain endpoint routing identity without URL credentials or query data."""
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return None
        host = parsed.hostname
        host = "[" + host + "]" if ":" in host else host
        authority = host + (":" + str(parsed.port) if parsed.port is not None else "")
        return urlunsplit((parsed.scheme, authority, parsed.path, "", ""))
    except ValueError:
        return None


@contextmanager
def record_local_stage(app, *, purpose, settings, source_id=None, path=None,
                       job_id=None, detail=None):
    """Journal a local interval before work; missing terminal state stays unknown."""
    if purpose not in {"asr_warmup", "audio_decode", "audio_decode_vad", "pcm_clip",
                       "vad_setup", "vad", "vad_finalize", "video_frame_decode", "media_probe"}:
        raise ValueError("Unsupported local processing stage")
    identifier = uuid.uuid4().hex
    started, clock = time.time(), time.perf_counter()
    with app.lock, app.store.db:
        source = app.store.db.execute(
            "SELECT version FROM documents WHERE source_id=? AND path=?", (source_id, str(path)),
        ).fetchone() if source_id is not None and path is not None else None
        request = {"purpose": purpose, "settings": settings, "source_id": source_id,
                   "source_version": source[0] if source else None,
                   "path_sha256": hashlib.sha256(str(path).encode()).hexdigest() if path is not None else None,
                   "context": detail or {}, "producer": "local-stage-v1"}
        metadata = {**(detail or {}), "purpose": purpose, "status": "pending",
                    "stage": (detail or {}).get("stage", "processing"),
                    "accounting_role": "local_stage", "metric": "local_stage_wall_ms",
                    "source_version": request["source_version"],
                    "request_fingerprint": hashlib.sha256(json.dumps(
                        request, sort_keys=True, default=str).encode()).hexdigest()}
        app.store.db.execute("INSERT INTO usage_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (identifier, source_id, job_id, str(path) if path is not None else None,
             "action", "local", None, "local", started, 0, None, None,
             None, None, None, json.dumps(metadata)))
    try:
        yield identifier
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata["status"] = (exc.code if isinstance(exc, FileMemError) else
                              type(exc).__name__ if isinstance(exc, Exception) else "interrupted")
        metadata["error_type"] = type(exc).__name__
        raise
    finally:
        with app.lock, app.store.db:
            app.store.db.execute("UPDATE usage_records SET duration_ms=?,detail=? WHERE id=?",
                ((time.perf_counter() - clock) * 1000, json.dumps(metadata), identifier))


@contextmanager
def record_index_attempt(app, *, source_id, job_id, paths, promotion):
    """Enclose the whole invocation, including lock wait, without replay authority.

    This parent interval is not additive with its source/provider children.
    The submission fingerprint is telemetry, not a reusable source snapshot.
    """
    identifier = uuid.uuid4().hex
    started, clock = time.time(), time.perf_counter()
    with app.lock, app.store.db:
        settings = app.store.settings()
        request = {"source_id": source_id, "paths": paths, "promotion": promotion,
                   "settings_at_submission": settings}
        detail = {"stage": "build", "purpose": "index_invocation", "status": "pending",
                  "metric": "index_invocation_wall_ms", "accounting_role": "envelope",
                  "includes_index_lock_wait": True,
                  "request_fingerprint": hashlib.sha256(json.dumps(
                      request, sort_keys=True, default=str).encode()).hexdigest()}
        app.store.db.execute("INSERT INTO usage_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (identifier, source_id, job_id, None, "action", None, None, None,
             started, 0, None, None, None, None, None, json.dumps(detail)))
    try:
        yield identifier, detail
        detail.setdefault("result_status", "completed")
        detail["status"] = detail["result_status"]
    except BaseException as exc:
        detail["status"] = (exc.code if isinstance(exc, FileMemError) else
                            type(exc).__name__ if isinstance(exc, Exception) else "interrupted")
        detail["error_type"] = type(exc).__name__
        raise
    finally:
        with app.lock, app.store.db:
            app.store.db.execute("UPDATE usage_records SET duration_ms=?,detail=? WHERE id=?",
                ((time.perf_counter() - clock) * 1000, json.dumps(detail), identifier))


@contextmanager
def record_model_attempt(app, *, run_id, model_step, settings, messages,
                         purpose, operation="answering", tools=None, finalizing=False):
    """Persist before dispatch and retain unknown usage after a process death.

    Yield a mutable provider usage dictionary. Complete-only gateways may leave
    it empty; unknown tokens/costs are never estimated. No source content, replay
    payload, grant or credentials is retained in this minimal telemetry record.
    """
    usage_id = uuid.uuid4().hex
    started, clock = time.time(), time.perf_counter()
    usage = {}
    detail = {"run_id": run_id, "model_step": model_step, "stage": "query",
              "accounting_role": "provider",
              "purpose": purpose, "status": "pending", "finalizing": finalizing,
              "metric": "model_attempt_wall_ms", "cached_prompt_tokens": None,
              "request_fingerprint": hashlib.sha256(json.dumps(
                  {"settings": settings, "messages": messages, "tools": tools,
                   "purpose": purpose}, sort_keys=True, default=str).encode()).hexdigest()}
    with app.lock, app.store.db:
        app.store.db.execute(
            "INSERT INTO usage_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (usage_id, None, None, None, operation, "answering",
             settings["models.answering.model"], redacted_destination(settings.get("models.answering.base_url")),
             started, 0, None, None, None, None, None, json.dumps(detail)),
        )
    try:
        yield usage
        detail["status"] = "completed"
    except BaseException as exc:
        detail["status"] = (exc.code if isinstance(exc, FileMemError) else
                            type(exc).__name__ if isinstance(exc, Exception) else "interrupted")
        detail["error_type"] = type(exc).__name__
        raise
    finally:
        elapsed = (time.perf_counter() - clock) * 1000
        detail["cached_prompt_tokens"] = usage.get("cached_prompt_tokens")
        with app.lock, app.store.db:
            app.store.db.execute(
                "UPDATE usage_records SET duration_ms=?, prompt_tokens=?, completion_tokens=?, "
                "total_tokens=?, detail=? WHERE id=?",
                (elapsed, usage.get("prompt_tokens"), usage.get("completion_tokens"),
                 usage.get("total_tokens"), json.dumps(detail), usage_id),
            )
