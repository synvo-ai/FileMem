"""The wall-time allowance shared by audio, video and page perception."""

import hashlib
import json
import threading
import time
from dataclasses import replace

from filemem.agent.service import RunService
from filemem.errors import FileMemError


class MediaTimeBudget(RunService):
    """The wall-time allowance shared by audio, video and page perception."""

    def media_remaining(self):
        reserve = max(self.run.settings.get("harness.media_reserve_seconds", 30),
                      self.run.budget.time_reserve_seconds())
        return max(0.0, min(
            self.run.settings.get("harness.media_max_seconds", 600) - self.run.media_budget_used_seconds,
            self.run.deadline - self.run.clock() - reserve,
            (self.run._media_active_deadline - self.run.clock()) if self.run._media_active_deadline is not None else float("inf")))

    def check(self):
        self.run.check_control()
        if self.run._media_active_deadline is not None and self.run.clock() >= self.run._media_active_deadline:
            message = ("Media action time allowance exhausted; completed units remain available."
                       if self.run._media_active_reserve_seconds else
                       "Shared audio/video budget exhausted; completed units remain available.")
            raise FileMemError(message, "media_budget_exhausted", 1)

    def work(self, function, *, media_mode=None, reserve_seconds=0.0):
        """Wait without retaining recursive app-lock ownership needed by workers."""
        from concurrent.futures import ThreadPoolExecutor
        condition = threading.Condition(self.run.app.lock)
        completed = False
        def execute():
            nonlocal completed
            try:
                return function()
            finally:
                with condition:
                    completed = True
                    condition.notify_all()
        started = self.run.clock()
        previous_deadline = self.run._media_active_deadline
        previous_reserve = self.run._media_active_reserve_seconds
        if media_mode is not None:
            self.run._media_active_deadline = started + max(0.0, self.media_remaining() - reserve_seconds)
            self.run._media_active_reserve_seconds = reserve_seconds
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="filemem-media") as pool:
                with condition:
                    future = pool.submit(execute)
                    # Condition releases/restores the full RLock recursion depth.
                    with self.run.metrics.lock_released():
                        condition.wait_for(lambda: completed)
                result = future.result()
        finally:
            if media_mode is not None:
                self.run.media_budget_used_seconds += max(0.0, self.run.clock() - started)
                action_limit_reached = bool(reserve_seconds and self.run.clock() >= self.run._media_active_deadline)
                self.run._media_active_deadline = previous_deadline
                self.run._media_active_reserve_seconds = previous_reserve
        if media_mode is not None and hasattr(result, "coverage"):
            exhausted = self.media_remaining() <= 0
            coverage = {**result.coverage, "media_budget_used_seconds": self.run.media_budget_used_seconds,
                        "media_budget_remaining_seconds": self.media_remaining(),
                        "media_budget_exhausted": exhausted}
            if reserve_seconds:
                coverage.update(media_action_limit_reached=action_limit_reached,
                                video_refinement_reserved_seconds=reserve_seconds)
            result = replace(result, coverage=coverage,
                             status="partial" if (exhausted or action_limit_reached) and result.status == "error"
                             else result.status)
        return result

    def asr_latency(self, source_id, path):
        backend = self.run.settings.get("models.asr.backend")
        model = self.run.settings.get("models.asr.model") or (
            "builtin.whisper-tiny" if backend == "builtin" else None
        )
        destination = "local" if backend == "builtin" else self.run.settings.get("models.asr.base_url")
        if not (backend and model and destination):
            return 8.0
        rows = self.run.app.store.db.execute(
            "SELECT duration_ms,detail FROM usage_records WHERE source_id=? AND path=? "
            "AND operation='asr' AND backend=? AND model=? AND destination=? "
            "ORDER BY started_at DESC LIMIT 40",
            (source_id, str(path), backend, model, destination),
        ).fetchall()
        values = []
        for row in rows:
            try:
                detail = json.loads(row["detail"] or "{}")
            except (TypeError, ValueError):
                continue
            if (isinstance(detail, dict) and detail.get("success") is not False
                    and type(row["duration_ms"]) is int and row["duration_ms"] >= 0):
                values.append(row["duration_ms"])
        if not values:
            return 8.0
        values.sort()
        middle = len(values) // 2
        median = (values[middle] if len(values) % 2
                  else (values[middle - 1] + values[middle]) / 2)
        return max(0.001, median / 1000.0)

    def vision_latency(self, source_id, path, tool, *, fallback):
        latency = self.run.action_costs.vision_latency_ms(source_id, path, {tool})
        return max(0.001, latency / 1000.0) if latency is not None else fallback

    def preflight(self, source_id, path, *, expected_seconds, action):
        """Fail before media dispatch when observed hard time cannot fit."""
        remaining = self.processing_remaining()
        estimate = max(0.0, float(expected_seconds))
        # This is a hard gate only when even the measured/fallback expected
        # work cannot fit. The receipt still reports partial when providers
        # fail or take longer than their successful historical median.
        if estimate > remaining:
            raise FileMemError(
                f"Cannot start {action}: estimated {estimate:.1f}s exceeds "
                f"the remaining {remaining:.1f}s processing budget after finalization reserve.",
                "media_blocked_by_budget", 2,
            )

    def processing_remaining(self):
        """Keep configured synthesis headroom and at least the existing 5s margin."""
        return max(0.0, self.run.deadline - self.run.clock() - max(5.0, self.run.budget.time_reserve_seconds()))

    @staticmethod
    def parse_facade_file_args(call, kind):
        try:
            args = json.loads(call.arguments)
        except (TypeError, json.JSONDecodeError) as exc:
            raise FileMemError(f"{kind} promotion arguments must be valid JSON.", "invalid_tool", 2) from exc
        if (not isinstance(args, dict) or set(args) != {"source_id", "path"}
                or not isinstance(args.get("source_id"), str) or not args["source_id"].strip()
                or not isinstance(args.get("path"), str) or not args["path"].strip()):
            raise FileMemError(f"{kind} promotion requires only source_id and path.", "invalid_tool", 2)
        return args

    def usage_recorder(self, operation, source_id, path, settings, *, detail_context=None, source_paths=None):
        """Persist bounded per-call usage for portable promotion providers."""
        return self.run.app._processing_usage_recorder(
            operation, source_id, path, settings,
            detail={"run_id": self.run.id, "stage": "query", **(detail_context or {})}, source_paths=source_paths)

    def describe_with_usage(self, settings, image, prompt, source_id, path,
                             authorize_send, check, *, tool, joint=False):
        """Call the controlled vision gateway and persist per-request telemetry."""
        remaining = self.processing_remaining()
        if remaining <= 0:
            raise FileMemError("No vision processing time remains after finalization reserve.",
                             "media_blocked_by_budget", 2)
        settings = {**settings, "_vision_deadline": min(
            settings.get("_vision_deadline", float("inf")), time.monotonic() + remaining)}
        usage = {}
        started_at = time.time()
        started = time.monotonic()
        succeeded = False
        text = None
        recorder = self.usage_recorder("vision", source_id, path, settings)
        try:
            describe = (self.run.app.vision_gateway.describe_many if joint
                        else self.run.app.vision_gateway.describe)
            with recorder.attempt(usage, inputs=image if joint else [image], prompt=prompt, settings=settings):
                text, blocks = self.run.app.provider_work(describe,
                    settings, image, "image/png", prompt, authorize_send, check, usage,
                )
            succeeded = True
            return text, blocks
        finally:
            recorder(
                started_at=started_at,
                duration_ms=(time.monotonic() - started) * 1000,
                request_bytes=sum(map(len, image)) if joint else len(image),
                response_bytes=(len(text.encode("utf-8")) if isinstance(text, str) else None),
                usage=usage,
                detail={"tool": tool, "success": succeeded},
            )

    def cached_query_text(self, source_id, resolved, extractor, query_hash):
        """One exact request receipt; never search by semantic similarity."""
        self.run.check(rehash=True)
        manifest = self.run.app.reusable_observation_manifest(
            source_id, resolved, "visual_query", query_hash=query_hash,
            producer=extractor, processing_fingerprint=self.run.observation_identity.run_fingerprint(
                extractor, "visual_query"))
        units = self.run.app.reusable_observation_units(manifest) if manifest else []
        self.run.check(rehash=True)
        if len(units) == 1 and isinstance(units[0].get("text"), str) and units[0]["text"].strip():
            # A manifest's child ID is a join, not authority to borrow another
            # source/query or to trust altered stored text.
            row = self.run.app.store.db.execute(
                "SELECT o.content_hash,o.extractor,o.query_hash,o.source_version,d.source_id,d.path "
                "FROM observations o JOIN chunks c ON c.id=o.evidence_id "
                "JOIN documents d ON d.id=c.document_id WHERE o.evidence_id=?",
                (units[0]["id"],)).fetchone()
            if (row is None or row["source_id"] != source_id or row["path"] != str(resolved)
                    or row["source_version"] != manifest["source_version"]
                    or row["extractor"] != extractor or row["query_hash"] != query_hash
                    or row["content_hash"] != hashlib.sha256(units[0]["text"].encode()).hexdigest()):
                raise FileMemError("Query observation receipt is stale or inconsistent.", "stale_evidence", 4)
            self.run.trace.append({"event": "query_observation_reuse", "producer": extractor,
                               "query_hash": query_hash, "semantic_support": "not_verified"})
            return units[0]["text"]
        return None
