"""Durable local ingestion queue; one daemon worker, no provider replay."""

import json
import threading
import time
import uuid

from filemem.errors import FileMemError


JOB_HEARTBEAT_SECONDS = 5.0


class IndexJobs:
    def __init__(self, app):
        self.app = app
        self.signals = {}

    def enqueue(self, source_id, paths=None, *, coalesce=True):
        source = self.app._source(source_id)
        if not source["active"]:
            raise FileMemError("Source is detached.", "permission_denied", 4)
        scope = None if not paths else sorted({str(p) for p in paths})
        prior = self.app.store.db.execute(
            "SELECT id, state, paths FROM jobs WHERE source_id=? "
            "AND state IN ('queued','running') ORDER BY updated_at, id LIMIT 1",
            (source_id,),
        ).fetchone()
        if prior is not None and coalesce:
            existing = json.loads(prior["paths"]) if prior["paths"] else None
            if existing is None:
                return prior["id"]
            if scope is None:
                if prior["state"] == "queued":
                    self.app.store.db.execute(
                        "UPDATE jobs SET paths=NULL, updated_at=? WHERE id=?",
                        (time.time(), prior["id"]),
                    )
                    return prior["id"]
            elif prior["state"] == "queued":
                merged = sorted(set(existing) | set(scope))[:1000]
                self.app.store.db.execute(
                    "UPDATE jobs SET paths=?, updated_at=? WHERE id=?",
                    (json.dumps(merged), time.time(), prior["id"]),
                )
                return prior["id"]
        if (
            self.app.store.db.execute(
                "SELECT count(*) FROM jobs WHERE state IN ('queued','running')"
            ).fetchone()[0]
            >= 1000
        ):
            raise FileMemError("Ingestion queue is full (1000).", "budget_exhausted", 1)
        self.app.store.db.execute(
            "DELETE FROM jobs WHERE state NOT IN ('queued','running') AND updated_at<?",
            (time.time() - 30 * 86400,),
        )
        if self.app.store.db.execute("SELECT count(*) FROM jobs").fetchone()[0] >= 5000:
            raise FileMemError("Job metadata quota reached (5000).", "budget_exhausted", 1)
        job_id = uuid.uuid4().hex
        self.app.store.db.execute(
            "INSERT INTO jobs VALUES(?, ?, 'queued', ?, NULL, NULL, ?)",
            (job_id, source_id, time.time(), json.dumps(scope) if scope is not None else None),
        )
        return job_id

    def run_one(self):
        app = self.app
        with app.lock, app.store.db:
            row = app.store.db.execute(
                "SELECT * FROM jobs WHERE state='queued' ORDER BY updated_at, id LIMIT 1"
            ).fetchone()
            if row is None:
                return False
            signal = threading.Event()
            self.signals[row["id"]] = signal
            app.store.db.execute(
                "UPDATE jobs SET state='running' WHERE id=?", (row["id"],)
            )
        result, error, state = None, None, "completed"
        heartbeat_stop = threading.Event()

        def heartbeat():
            while not heartbeat_stop.wait(JOB_HEARTBEAT_SECONDS):
                try:
                    with app.lock, app.store.db:
                        app.store.db.execute(
                            "UPDATE jobs SET updated_at=? WHERE id=? AND state='running'",
                            (time.time(), row["id"]),
                        )
                except Exception:
                    # The worker owns final state publication; a transient heartbeat
                    # failure must not turn a successful index into a retry.
                    continue

        heartbeat_thread = threading.Thread(
            target=heartbeat, name="filemem-job-heartbeat", daemon=True
        )
        heartbeat_thread.start()
        try:
            scope = json.loads(row["paths"]) if row["paths"] else None
            result = app._index(
                row["source_id"], signal, job_id=row["id"], paths=scope
            )
            if any(s["state"] == "partial" for s in result["sources"]):
                state = "partially_completed"
        except FileMemError as exc:
            error = exc.code
            state = "cancelled" if exc.code == "cancelled" else "failed"
        except Exception:
            error, state = "internal_error", "failed"
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=1)
            with app.lock, app.store.db:
                self.signals.pop(row["id"], None)
                app.store.db.execute(
                    "UPDATE jobs SET state=?, updated_at=?, result=?, error=? WHERE id=?",
                    (
                        state,
                        time.time(),
                        json.dumps(result) if result is not None else None,
                        error,
                        row["id"],
                    ),
                )
        return True


class IndexWorker:
    def __init__(self, app, interval=0.25):
        self.app, self.interval = app, interval
        self.stopping = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="filemem-ingestion", daemon=True
        )

    def _run(self):
        while not self.stopping.is_set():
            try:
                worked = self.app.jobs.run_one()
            except Exception:
                # Keep retrying local queue access; never log private exception bodies.
                worked = False
            if not worked:
                self.stopping.wait(self.interval)

    def __enter__(self):
        with self.app.lock, self.app.store.db:
            self.app.store.db.execute(
                "UPDATE jobs SET state='failed', error='external_processing_interrupted_no_auto_retry' "
                "WHERE state='running' AND id IN (SELECT job_id FROM job_external_calls)"
            )
            self.app.store.db.execute(
                "UPDATE jobs SET state='queued' WHERE state='running'"
            )
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopping.set()
        with self.app.lock:
            for signal in self.app.jobs.signals.values():
                signal.set()
        self.thread.join()
