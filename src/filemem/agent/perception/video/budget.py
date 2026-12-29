"""Time estimates and per-video pass limits."""

import json
import math
import re
from pathlib import Path

from filemem.agent.perception.video.limits import (
    SPARSE_VIDEO_FPS,
    SPARSE_VIDEO_MAX_FRAMES,
    SPARSE_VIDEO_MAX_SECONDS,
    SPARSE_VIDEO_SEGMENT_SECONDS,
    VIDEO_QUERY_PASSES_PER_VIDEO,
)
from filemem.agent.service import RunService
from filemem.errors import FileMemError


class VideoBudget(RunService):
    """Time estimates and per-video pass limits."""

    def preflight_seconds(self, path, source_id=None):
        """Use indexed duration, then a bounded selected-file R0 probe."""
        for item in self.run.evidence.values():
            if Path(item.path) == Path(path):
                match = re.search(
                    r"\bduration_seconds:\s*([0-9]+(?:\.[0-9]+)?)",
                    item.text or "", re.I,
                )
                if match:
                    value = float(match.group(1))
                    if math.isfinite(value) and value > 0:
                        return value
        source_id = source_id or next((
            item.source_id for item in self.run.evidence.values()
            if Path(item.path) == Path(path)
        ), None)
        if source_id is None:
            return SPARSE_VIDEO_MAX_SECONDS
        rows = self.run.app.store.db.execute(
            "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
            (source_id, str(path)),
        ).fetchall()
        for row in rows:
            try:
                value = json.loads(row["metadata"]).get("duration_seconds")
            except (TypeError, ValueError):
                continue
            if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
                return float(value)
        if source_id is not None:
            source = self.run.app._source(source_id)
            try:
                relative = Path(path).relative_to(Path(source["root"])).as_posix()
            except ValueError as exc:
                raise FileMemError(
                    "Video preflight path is outside the authorized source.",
                    "permission_denied",
                    4,
                ) from exc
            cache = getattr(self.run, "media_decode_cache", None)
            if cache is not None:
                # This remains the application's authorized FD-based R0 probe.
                measured = cache.obtain(
                    ("duration-v1", source_id, str(path)),
                    lambda: self.run.app._content_hash(Path(path)),
                    lambda: self.run.check(rehash=True),
                    lambda: self.run.app.probe_video_duration(source_id, relative),
                )
            else:
                measured = self.run.app.probe_video_duration(source_id, relative)
            if (isinstance(measured, (int, float)) and not isinstance(measured, bool)
                    and math.isfinite(measured) and measured > 0):
                return float(measured)
        return SPARSE_VIDEO_MAX_SECONDS

    def pass_key(self, source_id, resolved):
        return source_id, Path(resolved).resolve().as_posix()

    def check_pass(self, source_id, resolved, mode):
        """Bound repeated work per clip; the run deadline/tool cap bound breadth."""
        completed = self.run.video_inspection_passes.get(
            self.pass_key(source_id, resolved), set(),
        )
        # R3 dense and R4 query-conditioned passes are distinct fidelity
        # levels. Spending an optional generic R3 pass must not block the
        # question-conditioned R4 path.
        slot = mode
        key = self.pass_key(source_id, resolved)
        if slot == "query" and getattr(self.run, "video_query_pass_counts", {}).get(
                key, int(slot in completed)) < VIDEO_QUERY_PASSES_PER_VIDEO:
            return
        if slot in completed:
            if slot == "sparse":
                message = (
                    "This video already has sparse coverage in the current run. "
                    "Inspect a different candidate or refine its existing segment."
                )
            elif slot == "dense":
                message = (
                    "This video already used its optional dense pass in the current run. "
                    "Use existing observations or inspect another candidate."
                )
            else:
                message = (
                    f"This video already used its {VIDEO_QUERY_PASSES_PER_VIDEO} query-conditioned "
                    "passes in the current run. Use existing observations or inspect another candidate."
                )
            raise FileMemError(message, "video_inspection_budget", 2)

    def record_pass(self, source_id, resolved, mode):
        key = self.pass_key(source_id, resolved)
        if mode == "query":
            counts = self.run.__dict__.setdefault("video_query_pass_counts", {})
            counts[key] = counts.get(key, 0) + 1
        self.run.video_inspection_passes.setdefault(key, set()).add(mode)

    @staticmethod
    def sparse_call_estimate(duration_seconds, *, batch_size=1):
        """Estimate sparse vision requests after per-segment image batching."""
        try:
            duration = float(duration_seconds)
        except (TypeError, ValueError):
            duration = SPARSE_VIDEO_MAX_SECONDS
        if not math.isfinite(duration) or duration <= 0:
            duration = SPARSE_VIDEO_MAX_SECONDS
        from portable_file_parser.tools.media import sample_times, sparse_video_intervals
        ranges, _ = sparse_video_intervals(
            duration, SPARSE_VIDEO_MAX_SECONDS, SPARSE_VIDEO_SEGMENT_SECONDS,
        )
        try:
            batch_size = int(batch_size)
        except (TypeError, ValueError):
            batch_size = 1
        batch_size = min(8, max(1, batch_size))
        timestamps, _ = sample_times(
            ranges, SPARSE_VIDEO_FPS, SPARSE_VIDEO_MAX_FRAMES, preserve_windows=True,
        )
        per_segment = {}
        for timestamp in timestamps:
            segment_id = math.floor(timestamp / SPARSE_VIDEO_SEGMENT_SECONDS)
            per_segment[segment_id] = per_segment.get(segment_id, 0) + 1
        return sum(math.ceil(count / batch_size) for count in per_segment.values())
