"""Durable jobs, retry approvals and processing usage."""

import json
import time
import uuid
from datetime import datetime, timezone
from filemem.errors import FileMemError
from filemem.core import session_store


class OperationsUseCases:
    """Durable jobs, retry approvals and processing usage."""

    def job_list(self):
        with self.lock:
            return {
                "jobs": self._rows(
                    "SELECT id, source_id, state, updated_at, error FROM jobs ORDER BY updated_at DESC"
                )
            }

    def job_show(self, job_id: str):
        with self.lock:
            rows = self._rows("SELECT * FROM jobs WHERE id=?", (job_id,))
            if not rows:
                raise FileMemError("Job unavailable.", "not_found", 1)
            row = rows[0]
            row["result"] = json.loads(row["result"]) if row["result"] else None
            return row

    def job_cancel(self, job_id: str):
        with self.lock, self.store.db:
            row = self.job_show(job_id)
            signal = self.jobs.signals.get(job_id)
            if signal:
                signal.set()
            if row["state"] == "queued":
                self.store.db.execute(
                    "UPDATE jobs SET state='cancelled', updated_at=? WHERE id=?",
                    (time.time(), job_id),
                )
            return self.job_show(job_id)

    def recovery_list(self):
        from filemem.runs.checkpoint import PENDING, INFLIGHT, INVALID

        with self.lock, self.store.db:
            session_store.prune(self)
            # Discovery never returns checkpoint contents, questions or source paths.
            rows = self._rows(
                "SELECT id, session_id AS session, state, expires_at FROM recovery_decisions "
                "ORDER BY expires_at, id LIMIT 100"
            )
            for row in rows:
                row["state"] = {PENDING: "pending", INFLIGHT: "in_flight",
                                INVALID: "unavailable"}.get(row["state"], row["state"])
            return {"decisions": rows}

    def recovery_show(self, decision_id: str):
        from filemem.runs.recovery import preview

        with self.lock:
            return preview(self, decision_id)

    def recovery_resolve(self, decision_id: str, approve: bool = False):
        from filemem.runs.recovery import show, fingerprint
        from filemem.runs.checkpoint import PENDING, INVALID
        from filemem.agent.run import AgentRun
        from filemem.harness import ToolCallingStrategy

        with self.lock, self.store.db:
            # Corrupt journal payloads are deletable without decoding them.
            if not approve:
                removed = self.store.db.execute(
                    "DELETE FROM recovery_decisions WHERE id=? AND state=?",
                    (decision_id, INVALID),
                ).rowcount
                if removed:
                    return {"decision_id": decision_id, "state": "declined"}
            row, data = show(self, decision_id)
            if row["state"] not in {"pending", PENDING}:
                return {
                    "decision_id": decision_id,
                    "state": row["state"],
                    "replayed": False,
                }
            if not approve:
                self.store.db.execute(
                    "DELETE FROM recovery_decisions WHERE id=?", (decision_id,)
                )
                return {"decision_id": decision_id, "state": "declined"}
            strategy = self.strategy or ToolCallingStrategy()
            if row["state"] == PENDING:
                if data.get("checkpoint") is None or data.get("mode") != "checkpoint_resume":
                    raise FileMemError("Recovery checkpoint is missing; start a new request.", "session_unavailable", 1)
                if type(strategy) is not ToolCallingStrategy:
                    raise FileMemError("Recovery strategy changed; start a new request.", "state_changed", 4)
            elif data.get("checkpoint") is not None or data.get("mode", "fresh_retry") != "fresh_retry":
                raise FileMemError("Recovery decision is incompatible.", "session_unavailable", 1)
            session = self.load_session(row["session_id"])
            if (
                session.get("busy")
                or fingerprint(session) != data["session_fingerprint"]
            ):
                raise FileMemError(
                    "Recovery context changed; start a new request.", "state_changed", 4
                )
            self.acquire_run_slot()
            try:
                run = AgentRun(
                    self, data["question"], row["session_id"], continuation=data
                )
                self.store.db.execute(
                    "UPDATE recovery_decisions SET state='used' WHERE id=?",
                    (decision_id,),
                )
            except Exception:
                self.run_slots.release()
                raise
        try:
            for event in run.events(strategy, False):
                if event["type"] == "final":
                    return event["result"]
        finally:
            self.run_slots.release()

    def _processing_usage_recorder(self, operation, source_id, path, settings, *, job_id=None, detail=None, source_paths=None):
        from filemem.runs.processing_usage import ProcessingUsage
        return ProcessingUsage(self, operation, source_id, path, settings, job_id=job_id,
                               detail=detail, source_paths=source_paths)

    def _record_usage(
        self,
        *,
        source_id,
        job_id,
        path,
        operation,
        backend,
        model,
        destination,
        started_at,
        duration_ms,
        request_bytes=None,
        response_bytes=None,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        detail=None,
    ):
        """Append one local usage row for later analysis; never a provider bill."""
        with self.lock, self.store.db:
            self.store.db.execute(
                "INSERT INTO usage_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    uuid.uuid4().hex,
                    source_id,
                    job_id,
                    path,
                    operation,
                    backend,
                    model,
                    destination,
                    started_at,
                    int(duration_ms),
                    request_bytes,
                    response_bytes,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    json.dumps(detail, ensure_ascii=False) if detail else None,
                ),
            )

    def usage(self, source_id=None, operation=None, limit=50):
        """Recorded indexing and model-call usage for local analysis.

        Provider token counts appear only when the endpoint returned them. This
        is not a billing statement and covers only calls FileMem observed here.
        """
        if type(limit) is not int or not 1 <= limit <= 500:
            raise FileMemError("Usage limit must be 1–500.")
        from filemem.knowledge.analysis.action_costs import usage_summary
        if operation is not None and operation not in ("index", "asr", "vision", "answering", "action", "verification"):
            raise FileMemError("Unsupported usage operation.", "invalid_input", 2)
        with self.lock:
            clauses, params = [], []
            if source_id is not None:
                self._source(source_id)
                clauses.append("source_id=?")
                params.append(source_id)
            if operation is not None:
                clauses.append("operation=?")
                params.append(operation)
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            totals = {}

            def raw_rows():
                for row in self.store.db.execute(
                        "SELECT * FROM usage_records" + where + " ORDER BY started_at,id", params):
                    value = dict(row)
                    value["detail"] = json.loads(row["detail"]) if row["detail"] else None
                    total = totals.setdefault(row["operation"],
                                              {"calls": 0, "duration_ms": 0, "total_tokens": 0})
                    total["calls"] += 1
                    total["duration_ms"] += row["duration_ms"] or 0
                    total["total_tokens"] += int(row["total_tokens"] or 0)
                    yield value

            accounting = usage_summary(raw_rows(), ordered=True)
            records = []
            for row in self.store.db.execute(
                    "SELECT * FROM usage_records" + where + " ORDER BY started_at DESC,id DESC LIMIT ?",
                    (*params, limit)):
                value = {key: row[key] for key in (
                    "source_id", "path", "operation", "backend", "model", "destination",
                    "duration_ms", "request_bytes", "response_bytes", "prompt_tokens",
                    "completion_tokens", "total_tokens")}
                value["started_at"] = datetime.fromtimestamp(row["started_at"], timezone.utc).isoformat()
                value["detail"] = json.loads(row["detail"]) if row["detail"] else None
                records.append(value)
            return {
                "records": records,
                "totals": totals,
                "accounting": accounting,
                "matched_records": accounting["attempts"],
                "returned_records": len(records),
                "coverage": "Recorded attempts only. Totals are known subtotals; accounting marks missing tokens and pending durations unknown. Display limit does not truncate accounting. Not a billing statement.",
            }
