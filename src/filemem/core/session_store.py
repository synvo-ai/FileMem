"""Bounded owner-local retained sessions. No pickle or executable serialization."""

import json
import time
from dataclasses import asdict
from types import SimpleNamespace

from filemem.errors import FileMemError
from filemem.files.filesystem_tools import FilesystemTools, Observation
from filemem.knowledge.policy.contracts import Evidence
from filemem.knowledge.policy import working_state
from filemem.core import result_objects

MAX_SESSION_BYTES = 1024 * 1024


def encode(session, objects=None, *, fingerprint=False):
    payload = {
        "schema": 1,
        "history": session.get("history", []),
        "lineage": [asdict(item) for item in session.get("lineage", [])],
        "filesystem": [asdict(item) for item in session.get("filesystem", {}).values()],
        "used_memory": session.get("used_memory", False),
        "cwd": session.get("cwd"),
        "results": session.get("results", {}),
        "policy_revision": session.get("policy_revision"),
        "working_state": working_state.validate(session.get("working_state"), session.get("results", {})),
    }
    if objects is not None or fingerprint:
        data = result_objects.validate_results(payload.pop("results"))
        payload["schema"] = 2
        payload["results_object"] = result_objects.descriptor(data)
    raw = json.dumps(payload, ensure_ascii=False)
    if len(raw.encode()) > MAX_SESSION_BYTES:
        raise FileMemError(
            "Retained session exceeds the 1 MiB bound.", "budget_exhausted", 1
        )
    if objects is not None:
        objects.put(data)
    return raw


def decode(raw, objects=None):
    try:
        if len(raw.encode()) > MAX_SESSION_BYTES:
            raise ValueError()
        data = json.loads(raw)
        if data["schema"] not in (1, 2):
            raise ValueError()
        if data["schema"] == 2:
            if objects is None or "results" in data:
                raise ValueError()
            data["results"] = objects.get(data["results_object"])
        observations = [
            Observation(**{**item, "signature": tuple(item["signature"])})
            for item in data["filesystem"]
        ]
        return {
            "history": data["history"],
            "lineage": [Evidence(**item) for item in data["lineage"]],
            "filesystem": {(item.source_id, item.path): item for item in observations},
            "used_memory": data["used_memory"],
            "cwd": data["cwd"],
            "busy": False,
            "results": data.get("results", {}),
            "working_state": working_state.validate(data.get("working_state"), data.get("results", {})),
            "policy_revision": data.get("policy_revision"),
            "retained": True,
            "last_activity": time.time(),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise FileMemError(
            "Saved session is corrupt or incompatible.", "session_unavailable", 1
        ) from exc


def validate(app, session):
    # One locked validation pass: preserve all binding/access checks but hash
    # each document once even when a saved session contains many of its chunks.
    app._validate_evidence_batch(session.get("lineage", []))
    run = SimpleNamespace(app=app)
    FilesystemTools(run, session).check(rehash=True)


def prune(app):
    # Eligibility is checked on every load, not just at cleanup time.
    now = time.time()
    app.store.db.execute("DELETE FROM recovery_decisions WHERE expires_at<=?", (now,))
    expired = [
        row[0]
        for row in app.store.db.execute(
            "SELECT id FROM retained_sessions WHERE expires_at<=?", (now,)
        )
    ]
    app.store.db.execute("DELETE FROM retained_sessions WHERE expires_at<=?", (now,))
    for sid in expired:
        app.store.db.execute("DELETE FROM recovery_decisions WHERE session_id=?", (sid,))
        for active_session, cancellation in app.active_runs.values():
            if active_session == sid:
                cancellation.set()
        app.sessions.pop(sid, None)
    return len(expired)
