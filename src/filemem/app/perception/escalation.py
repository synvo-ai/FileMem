"""Ranked observation actions for unmet claims."""

import json
import math
from pathlib import Path
from filemem.errors import FileMemError
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, supports
from filemem.knowledge.calibration.certification import CLAIM_TYPES, unread_visual_pages
from filemem.app.limits import (
    VISUAL_PAGE_CLAIMS,
)


class EscalationUseCases:
    """Ranked observation actions for unmet claims."""

    def plan_escalation(
        self,
        query: str,
        claim_type: str,
        source_id: str | None = None,
        limit: int = 10,
    ):
        """Deterministic certification-driven escalation plan for a claim.

        Report whether the current live-valid evidence for a query already
        certifies ``claim_type`` and, when it does not, which documents could
        have their resolution raised. It performs no extraction and reads no
        file bodies: escalation stays the existing grant-gated path-scoped
        index. Certification is a deterministic representation-capability lookup
        (see knowledge/certification.py), not a confidence score or a
        factual-support check.
        """
        self._require_escalation_enabled()
        if claim_type not in CLAIM_TYPES:
            raise FileMemError(
                "Unsupported claim type. Use one of: " + ", ".join(CLAIM_TYPES) + ".",
                "invalid_input",
                2,
            )
        if not isinstance(query, str) or not query.strip():
            raise FileMemError("A non-empty query is required.", "invalid_input", 2)
        if type(limit) is not int or not 1 <= limit <= 50:
            raise FileMemError("Plan limit must be 1–50.")
        with self.lock:
            if source_id is not None:
                self._source(source_id)
            # Apply source scope inside retrieval, before any top-k selection.
            # The shared policy boundary admits at most twenty selected hits.
            retrieval_limit = min(20, limit)
            trace = self._retrieve(query, retrieval_limit, source_id=source_id)
            hits = [item for item in trace.hits if source_id is None or item.source_id == source_id][:limit]
            from filemem.knowledge.analysis.escalation import normalize_bm25
            normalized_scores = normalize_bm25(item.score for item in hits)
            satisfying, candidates, blocked = [], [], []
            seen = set()
            for item, normalized_score in zip(hits, normalized_scores):
                source = self._source(item.source_id)
                retrieval_score = round(normalized_score, 6)
                try:
                    relative = Path(item.path).relative_to(Path(source["root"])).as_posix()
                except ValueError:
                    relative = item.path
                if claim_type in item.certifies:
                    satisfying.append(
                        {
                            "source_id": item.source_id,
                            "path": relative,
                            "locator": item.locator,
                            "start_line": item.start_line,
                            "end_line": item.end_line,
                        }
                    )
                    continue
                visual_pages = (
                    unread_visual_pages(item.text)
                    if claim_type in VISUAL_PAGE_CLAIMS
                    and Path(item.path).suffix.lower() == ".pdf"
                    else []
                )
                for page, images in visual_pages:
                    if (item.source_id, item.path, page) in seen:
                        continue
                    seen.add((item.source_id, item.path, page))
                    candidate = {
                            "source_id": item.source_id,
                            "path": relative,
                            "page": page,
                            "embedded_images": images,
                            "action": "inspect_image_page",
                            "grant_required": True,
                            "retrieval_score": retrieval_score,
                            "cost_class": "vision_page",
                        }
                    self._attach_escalation_cost(
                        candidate, source_id=item.source_id, path=item.path,
                        operation="vision", expected_calls=1,
                        fallback_divisor=3.0,
                    )
                    candidates.append(candidate)
                if visual_pages:
                    continue
                key = (item.source_id, item.path)
                if key in seen:
                    continue
                seen.add(key)
                row = self.store.db.execute(
                    "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                    (item.source_id, item.path),
                ).fetchone()
                metadata = json.loads(row["metadata"]) if row else {}
                level = metadata.get("level")
                suffix = Path(item.path).suffix.lower()
                audio = suffix in AUDIO_SUFFIXES
                image = suffix in IMAGE_SUFFIXES
                top = 3 if (audio or image) else 2
                if level is not None and level >= top:
                    blocked.append(
                        {"source_id": item.source_id, "path": relative, "level": level}
                    )
                    continue
                if not audio and not image and not supports(Path(item.path)):
                    blocked.append(
                        {"source_id": item.source_id, "path": relative, "level": level}
                    )
                    continue
                candidate = {
                        "source_id": item.source_id,
                        "path": relative,
                        "level": level,
                        "action": (
                            "escalate_model" if (audio or image) else "escalate_local"
                        ),
                        "grant_required": bool(audio or image),
                        "retrieval_score": retrieval_score,
                        "cost_class": "vision" if (audio or image) else "local",
                    }
                if image:
                    self._attach_escalation_cost(
                        candidate, source_id=item.source_id, path=item.path,
                        operation="vision", expected_calls=1,
                        fallback_divisor=4.0,
                    )
                elif audio:
                    # Every ASR chunk is capped at 30 seconds. Duration gives
                    # a conservative ceiling on provider calls, even though
                    # silence/VAD may make the realized count much smaller.
                    duration = metadata.get("duration_seconds")
                    try:
                        duration = float(duration)
                    except (TypeError, ValueError):
                        duration = None
                    expected_calls = (
                        max(1, math.ceil(duration / 30.0))
                        if duration is not None and math.isfinite(duration) and duration > 0
                        else None
                    )
                    self._attach_escalation_cost(
                        candidate, source_id=item.source_id, path=item.path,
                        operation="asr", expected_calls=expected_calls,
                        fallback_divisor=4.0,
                    )
                    estimate = candidate["cost_estimate"]
                    estimate["call_bound"] = (
                        "ceil(duration_seconds / 30); conservative upper bound, actual VAD chunks may be fewer"
                        if expected_calls is not None else "unavailable_without_indexed_duration"
                    )
                    estimate["duration_seconds"] = duration if expected_calls is not None else None
                    if (
                        expected_calls is not None
                        and estimate.get("status") == "unavailable"
                    ):
                        # Preserve duration sensitivity even before telemetry
                        # exists. The divisor is a labeled relative cost-class
                        # heuristic, not an invented millisecond estimate.
                        candidate["priority"] = round(
                            retrieval_score / (4.0 * expected_calls), 6
                        )
                        candidate["priority_basis"] = (
                            "retrieval_score_per_duration_bound_cost_class"
                        )
                else:
                    candidate["cost_estimate"] = {
                        "status": "unavailable",
                        "reason": "local parser cost is not yet recorded per document",
                        "metric": "provider_wall_ms",
                    }
                    candidate["priority"] = round(retrieval_score, 6)
                    candidate["priority_basis"] = "retrieval_score_local_fallback"
                candidates.append(candidate)
            candidates.sort(
                key=lambda entry: (
                    -entry.get("priority", 0.0),
                    entry["source_id"],
                    entry["path"],
                    entry.get("page", 0),
                )
            )
            blocked.sort(key=lambda entry: (entry["source_id"], entry["path"]))
            return {
                "query": query,
                "claim_type": claim_type,
                "satisfied": bool(satisfying),
                "satisfying": satisfying,
                "candidates": candidates,
                "blocked": blocked,
                "coverage": "Deterministic certification lookup over that query's live-valid lexical top-k only; not proof of absence or complete coverage. Where same-source successful usage samples match the configured producer, candidate latency uses the observed median call duration; one-call image/page actions can estimate total latency, while unknown full-file call counts expose per-call cost only. Other candidates use a labeled cost-class fallback. Relevance is a direction-correct normalized BM25 score within the returned batch, not a relevance probability. These scores are not calibrated VOI or factual-support probabilities. Escalation re-runs local layers and runs model layers only under their existing grants; certification is a representation capability, not factual support.",
            }

    def _attach_escalation_cost(self, candidate, *, source_id, path, operation,
                                expected_calls, fallback_divisor):
        """Attach a transparent same-source latency estimate to one action."""
        settings = self.store.settings()
        if operation == "asr":
            backend = settings.get("models.asr.backend")
            model = settings.get("models.asr.model") or (
                "builtin.whisper-tiny" if backend == "builtin" else None
            )
            destination = "local" if backend == "builtin" else settings.get("models.asr.base_url")
            accepted_tools = {"portable_audio", None}
        else:
            backend = settings.get("models.vision.backend")
            if backend == "main":
                model = settings.get("models.answering.model")
                destination = settings.get("models.answering.base_url")
            else:
                model = settings.get("models.vision.model")
                destination = settings.get("models.vision.base_url")
            accepted_tools = {"inspect_image"}

        samples = []
        if backend and model and destination:
            rows = self.store.db.execute(
                "SELECT duration_ms,request_bytes,response_bytes,total_tokens,detail "
                "FROM usage_records WHERE source_id=? AND operation=? AND backend=? "
                "AND model=? AND destination=? ORDER BY started_at DESC LIMIT 200",
                (source_id, operation, backend, model, destination),
            ).fetchall()
            for row in rows:
                try:
                    detail = json.loads(row["detail"] or "{}")
                except (TypeError, ValueError):
                    continue
                if not isinstance(detail, dict) or detail.get("success") is False:
                    continue
                if detail.get("tool") not in accepted_tools:
                    continue
                if type(row["duration_ms"]) is not int or row["duration_ms"] < 0:
                    continue
                samples.append(row)

        if samples:
            def median(values):
                values = sorted(values)
                middle = len(values) // 2
                if len(values) % 2:
                    return values[middle]
                return (values[middle - 1] + values[middle]) / 2

            duration = median([int(row["duration_ms"]) for row in samples])
            bytes_in = [int(row["request_bytes"]) for row in samples if row["request_bytes"] is not None]
            bytes_out = [int(row["response_bytes"]) for row in samples if row["response_bytes"] is not None]
            tokens = [int(row["total_tokens"]) for row in samples if row["total_tokens"] is not None]
            estimated_total = duration * expected_calls if expected_calls is not None else None
            candidate["cost_estimate"] = {
                "status": "estimated" if expected_calls is not None else "per_call_only",
                "metric": "provider_wall_ms",
                "expected_calls": expected_calls,
                "median_observed_call_ms": duration,
                "estimated_total_ms": estimated_total,
                "median_request_bytes": median(bytes_in) if bytes_in else None,
                "median_response_bytes": median(bytes_out) if bytes_out else None,
                "median_provider_tokens": median(tokens) if tokens else None,
                "sample_count": len(samples),
                "scope": "same_source_backend_model_destination_and_tool",
            }
            if estimated_total is not None:
                candidate["priority"] = round(
                    candidate["retrieval_score"] / max(1.0, estimated_total / 1000.0),
                    6,
                )
                candidate["priority_basis"] = "retrieval_score_per_observed_second"
            else:
                candidate["priority"] = round(
                    candidate["retrieval_score"] / fallback_divisor, 6
                )
                candidate["priority_basis"] = "retrieval_score_cost_class_fallback"
            return

        candidate["cost_estimate"] = {
            "status": "unavailable",
            "metric": "provider_wall_ms",
            "expected_calls": expected_calls,
            "reason": "no matching successful usage samples for this source and configured provider",
        }
        candidate["priority"] = round(
            candidate["retrieval_score"] / fallback_divisor, 6
        )
        candidate["priority_basis"] = "retrieval_score_cost_class_fallback"
