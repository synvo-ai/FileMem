"""Single-use owner approvals for bounded fresh retries or checkpoint continuation."""

import hashlib
import json
import math
import time
import uuid

from filemem.errors import FileMemError
from filemem.core import session_store
from filemem.runs import checkpoint as run_checkpoint


def fingerprint(session):
    return hashlib.sha256(session_store.encode(session, fingerprint=True).encode()).hexdigest()


def offer(run, error, *, inflight=False, boundary=None):
    if (
        not run.session
        or not run.retained
        or error.code not in {"budget_exhausted", "provider_error", "no_progress"}
    ):
        return None
    app = run.app
    with app.lock, app.store.db:
        if app.store.revision() != run.revision or run.cancelled.is_set():
            return None
        if run.session_expires_at is not None and time.time() >= run.session_expires_at:
            return None
        settings = dict(run.settings)
        # Ceilings match the configurable maximums: an approved retry must never
        # propose less than the run already had.
        for key, ceiling, delta in (
            ("harness.max_steps", 100, 5),
            ("harness.max_tool_calls", 100, 4),
            ("harness.max_seconds", 3600, 60),
        ):
            settings[key] = min(ceiling, settings[key] + delta)
        seconds = run.prior_seconds + max(0, run.clock() - run.started)
        if (
            run.calls >= settings["harness.max_steps"]
            or seconds >= settings["harness.max_seconds"]
        ):
            return None
        session = app.sessions[run.session]
        session_store.validate(app, session)
        session["retained"] = True
        # Journaling is not owner activity: never renew an existing expiry.
        saved = app.store.db.execute(
            "SELECT expires_at FROM retained_sessions WHERE id=?", (run.session,)
        ).fetchone()
        if not inflight or saved is None:
            app.save_session(run.session)
        expiry = min(
            time.time() + 86400,
            app.store.db.execute(
                "SELECT expires_at FROM retained_sessions WHERE id=?", (run.session,)
            ).fetchone()[0],
        )
        if inflight and run.session_expires_at is None:
            run.session_expires_at = app.store.db.execute(
                "SELECT expires_at FROM retained_sessions WHERE id=?", (run.session,)
            ).fetchone()[0]
        app.store.db.execute(
            "DELETE FROM recovery_decisions WHERE expires_at<=?", (time.time(),)
        )
        if (
            app.store.db.execute("SELECT count(*) FROM recovery_decisions").fetchone()[
                0
            ]
            >= 100
        ):
            return None
        decision_id = uuid.uuid4().hex
        payload = {
            "mode": "fresh_retry",
            "question": run.question,
            "session": run.session,
            "run_id": run.id,
            "settings": settings,
            "revision": run.revision,
            "model_calls": run.calls,
            "tool_calls": run.tool_calls,
            "seconds": seconds,
            "session_fingerprint": fingerprint(session),
            "prompts": run.prompt_manifest,
        }
        checkpoint = run_checkpoint.capture(run, before_send=inflight, boundary=boundary) if error.code == "provider_error" else None
        if checkpoint is not None:
            payload.update(mode="checkpoint_resume", checkpoint=checkpoint)
            if len(json.dumps(payload, ensure_ascii=False).encode()) > run_checkpoint.MAX_DECISION_BYTES:
                payload.pop("checkpoint")
                payload["mode"] = "fresh_retry"
        state = run_checkpoint.PENDING if payload["mode"] == "checkpoint_resume" else "pending"
        if inflight:
            if payload["mode"] != "checkpoint_resume":
                return None
            state = run_checkpoint.INFLIGHT
            payload["interrupted_at"] = time.time()
            payload["interrupted_time_limit"] = run.settings["harness.max_seconds"]
            payload["seconds"] = run.prior_seconds + max(0, run.clock() - run.started)
            payload["interrupted"] = False
            payload["interrupted_phase"] = "tool_batch" if boundary is not None else "model"
            # Leave bounded space for restart's updated elapsed-time scalar.
            if (payload["seconds"] >= run.settings["harness.max_seconds"]
                    or len(json.dumps(payload, ensure_ascii=False).encode()) > run_checkpoint.MAX_DECISION_BYTES - 128):
                return None
        app.store.db.execute(
            "INSERT INTO recovery_decisions VALUES(?, ?, ?, ?, ?)",
            (decision_id, run.session, state, expiry, json.dumps(payload, ensure_ascii=False)),
        )
        return decision_id


def journal(run):
    if not (run.checkpoint_supported and run.loop_checkpoint and run.tool_calls
            and run.retained and run.session):
        return None
    return offer(run, FileMemError("Answering request in flight", "provider_error", 1), inflight=True)


def journal_tool(run):
    if not run.tool_checkpoint:
        return None
    return offer(run, FileMemError("Tool request in flight", "provider_error", 1),
                 inflight=True, boundary=run.tool_checkpoint)


def clear_journal(run, decision_id):
    if decision_id:
        with run.app.lock, run.app.store.db:
            run.app.store.db.execute(
                "DELETE FROM recovery_decisions WHERE id=? AND state=?",
                (decision_id, run_checkpoint.INFLIGHT),
            )


def recover_interrupted(app):
    """Startup only, under exclusive instance ownership; never performs I/O to a provider."""
    now = time.time()
    # Fetch only IDs together; up to 100 full 1-MiB payloads must not be loaded
    # into memory at once. Startup holds exclusive instance ownership.
    for identity in app.store.db.execute(
        "SELECT id FROM recovery_decisions WHERE state=?", (run_checkpoint.INFLIGHT,)
    ).fetchall():
        row = app.store.db.execute("SELECT id, payload FROM recovery_decisions WHERE id=?",
                                   (identity["id"],)).fetchone()
        try:
            if len(row["payload"].encode()) > run_checkpoint.MAX_DECISION_BYTES:
                raise ValueError()
            data = json.loads(row["payload"])
            if not isinstance(data, dict) or not {
                "question", "session", "run_id", "settings", "revision", "model_calls",
                "tool_calls", "session_fingerprint", "prompts", "checkpoint",
            } <= data.keys():
                raise ValueError()
            limit, started, seconds = (data["interrupted_time_limit"],
                                       data["interrupted_at"], data["seconds"])
            if (not all(isinstance(v, (int, float)) and math.isfinite(v)
                        for v in (limit, started, seconds))
                    or not 0 <= seconds <= limit <= 3600
                    or data["mode"] != "checkpoint_resume" or "checkpoint" not in data):
                raise ValueError()
            data["seconds"] = limit if now < started else min(limit, seconds + now - started)
            data["interrupted"] = True
            app.store.db.execute(
                "UPDATE recovery_decisions SET state=?, payload=? WHERE id=?",
                (run_checkpoint.PENDING, json.dumps(data, ensure_ascii=False), row["id"]),
            )
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
            app.store.db.execute("UPDATE recovery_decisions SET state=? WHERE id=?",
                                 (run_checkpoint.INVALID, row["id"]))


def show(app, decision_id):
    row = app.store.db.execute(
        "SELECT * FROM recovery_decisions WHERE id=?", (decision_id,)
    ).fetchone()
    if row is None or row["expires_at"] <= time.time():
        raise FileMemError("Recovery decision unavailable or expired.", "not_found", 1)
    if row["state"] == run_checkpoint.INVALID:
        raise FileMemError("Interrupted checkpoint is unavailable; decline it and start a new request.",
                         "session_unavailable", 1)
    data = json.loads(row["payload"])
    if data["revision"] != app.store.revision():
        raise FileMemError(
            "Recovery decision invalidated by an access/data change.",
            "state_changed",
            4,
        )
    return row, data


def preview(app, decision_id):
    row, data = show(app, decision_id)
    checkpoint = data.get("mode") == "checkpoint_resume"
    return {
        "id": decision_id,
        "state": {run_checkpoint.PENDING: "pending", run_checkpoint.INFLIGHT: "in_flight"}.get(row["state"], row["state"]),
        "mode": "checkpoint_resume" if checkpoint else "fresh_retry",
        "interrupted_phase": data.get("interrupted_phase", "model" if checkpoint else None),
        "session": row["session_id"],
        "expires_at": row["expires_at"],
        "parent_run": data["run_id"],
        "destination": data["settings"]["models.answering.base_url"],
        "model": data["settings"]["models.answering.model"],
        "used": {k: data[k] for k in ("model_calls", "tool_calls", "seconds")},
        "proposed_totals": {
            k: data["settings"][k]
            for k in (
                "harness.max_steps",
                "harness.max_tool_calls",
                "harness.max_seconds",
            )
        },
        "warning": (
            "Continues from completed tool work; completed tools are not automatically replayed. "
            "A new model request is sent, not a provider stream resume. "
            if checkpoint else
            "Starts a fresh linked attempt from the last successful chat, not mid-run resume. Failed tool work is repeated. "
        ) + "Previous provider completion/billing may be uncertain; retry can incur additional charges. Cost is unknown. No access grants change."
        + (" Interrupted request: elapsed time through restart (including downtime) was conservatively charged; a backwards clock charges the original time limit."
           if data.get("interrupted") else "")
        + (" Interrupted tool outcome is unknown: it may have completed or incurred charges. "
           "Unfinished batch calls are not replayed; the model receives failure observations and may choose new tools under normal checks."
           if data.get("interrupted_phase") == "tool_batch" else ""),
    }
