"""Sparse, dense and question-focused passes over one video."""

import copy
from dataclasses import replace
from pathlib import Path

from filemem.agent.evidence.result_views import summarize_sparse_video
from filemem.agent.perception.policy import MEDIA_INSPECTION_FAILURES
from filemem.agent.perception.query_keys import normalized_query_hash
from filemem.agent.perception.timed_units import timed_observation
from filemem.agent.perception.video.request import parse_video_request
from filemem.agent.perception.video.limits import (
    SPARSE_VIDEO_FPS,
    SPARSE_VIDEO_MAX_FRAMES,
    SPARSE_VIDEO_MAX_IMAGE_EDGE,
    SPARSE_VIDEO_MAX_IMAGE_PIXELS,
    SPARSE_VIDEO_MAX_SECONDS,
    SPARSE_VIDEO_SEGMENT_SECONDS,
    VIDEO_REFINEMENT_MAX_FRAMES,
    VIDEO_REFINEMENT_MAX_IMAGE_PIXELS,
)
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.ingestion.portable.media import FileMemVisionProviders, observation_result, run_video
from filemem.providers.vision_gateway import vision_active

_SPARSE_PRODUCER = "builtin.vision.portable_video"


class VideoPasses(RunService):
    """Sparse, dense and question-focused passes over one video."""

    def __init__(self, run):
        super().__init__(run)
        # Results of question-focused passes, by file state, interval and question.
        self._query_results = {}

    def caption(self, call):
        request = parse_video_request(call)
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": request.source_id, "path": request.path})
        key = self._query_key(request, resolved) if request.mode == "query" else None
        result = self._reuse_in_run(request, key)
        if result is None:
            result = self._inspect(request, resolved)
            if key is not None and result.get("status") == "ok" and result.get("frames"):
                self._query_results[key] = (request.count, copy.deepcopy(result))
        if request.adjustment is not None:
            result["inspected_range"] = request.adjustment["inspected"]
            result["range_adjustment"] = request.adjustment
        return result

    def _query_key(self, request, resolved):
        try:
            stat = Path(resolved).stat()
        except OSError:
            return None
        return (self.run.video_budget.pass_key(request.source_id, resolved),
                (stat.st_size, stat.st_mtime_ns),
                round(float(request.start), 3), round(float(request.end), 3),
                normalized_query_hash(request.question))

    def _reuse_in_run(self, request, key):
        """Return the earlier result for this interval and question, if it is enough."""
        count, result = self._query_results.get(key, (0, None))
        if result is None or request.count > count:
            return None
        self.run.check(rehash=True)
        return {
            **copy.deepcopy(result),
            "reused_in_run": True,
            "pass_consumed": False,
            "reuse_note": (
                "This window was already inspected with the same question in this run; "
                "the existing observation is returned without a new pass. Ask a different "
                "question or use a larger count to inspect again."
            ),
        }

    def _inspect(self, request, resolved):
        """Return the stored observation for this request or make a new pass."""
        from filemem.knowledge.evidence.observation_queries import query_dependency

        if not vision_active(self.run.settings):
            raise FileMemError(
                "Video perception requires an active vision backend.",
                "parser_vision_disabled", 6,
            )
        dependency = query_dependency(request.question) if request.mode == "query" else None
        if dependency is not None:
            request.question = dependency["effective_query"]
        visual = self._stored(request, resolved)
        if visual is None:
            if request.mode != "sparse" and not request.has_interval:
                self._require_sparse_map(request, resolved)
            visual = self._watch(request, resolved)
            coverage = visual.get("coverage") or {}
            if not visual.get("frames") and (
                    coverage.get("media_budget_exhausted") or coverage.get("media_action_limit_reached")):
                return {**visual, "status": "partial", "evidence": []}
        else:
            visual["query"] = request.question
        if dependency is not None:
            visual["query_dependency"] = dependency
        if request.key is not None:
            visual["_manifest_query_hash"] = request.key
        visual = self.run.observation_store.register(
            request.source_id, resolved, visual, request.producer, context=request.context)
        if request.mode == "sparse":
            self.run.soundtrack.attach(visual, request.source_id, resolved)
            return summarize_sparse_video(visual)
        visual["audio_transcript"] = {
            "mode": "audio", "status": "reused", "observations": [],
            "warnings": ["Audio perception is produced by the sparse pass."]}
        return visual

    def _stored(self, request, resolved):
        manifest = self._manifest(request.source_id, resolved, request.producer, request.mode,
                                  query_hash=request.key)
        units = self.run.app.reusable_observation_units(manifest) if manifest is not None else []
        if not units:
            return None
        return {
            "mode": request.mode, "status": manifest.get("status", "ok"),
            "coverage": manifest["coverage"],
            "warnings": manifest["warnings"],
            "frames": [timed_observation(unit) for unit in units],
        }

    def _manifest(self, source_id, resolved, producer, mode, **key):
        return self.run.app.reusable_observation_manifest(
            source_id, resolved, mode, producer=producer,
            processing_fingerprint=self.run.observation_identity.run_fingerprint(producer, mode),
            **key,
        )

    def _require_sparse_map(self, request, resolved):
        """A close look without a full interval needs the map of the whole video."""
        from filemem.runs.media_progress import MediaProgress

        manifest = self._manifest(request.source_id, resolved, _SPARSE_PRODUCER, "sparse")
        if manifest is not None and self.run.app.reusable_observation_units(manifest):
            return
        start = float(request.start or 0)
        progress = MediaProgress(self.run, request.source_id, resolved, _SPARSE_PRODUCER, "sparse")
        # A map that is still incomplete is enough for the part it covers.
        if request.end is None or request.end <= start or not progress.covers(start, float(request.end)):
            raise FileMemError(
                "A current sparse R2 video map is required before dense R3 or "
                "query-conditioned R4 inspection. Run caption_video_sparse, read "
                "its segment map, then choose one segment.",
                "video_sparse_required", 2,
            )

    def _watch(self, request, resolved):
        """Make one pass with the main vision model and return its observation."""
        is_sparse = request.mode == "sparse"
        self.run.video_budget.check_pass(request.source_id, resolved, request.mode)
        # Check every permission before the first provider call. A sparse pass
        # also sends audio, which has its own grant.
        soundtrack_mode = self.run.soundtrack.mode if is_sparse else "off"
        self.run.document_budget.authorize_page_views(request.source_id)
        if soundtrack_mode == "transcribe":
            self.run.app._authorize_audio(request.source_id, self.run.settings)
        available = self.run.media_time.media_remaining()
        options = self._options(request, available)
        reserve = 0.0
        if is_sparse and self.run.calls > 0 and soundtrack_mode == "off":
            reserve = min(options.limits.request_timeout_seconds, available / 4)
            options = replace(options, limits=replace(options.limits, timeout_seconds=max(
                .001, min(options.limits.timeout_seconds, available - reserve))))
        observation = self.run.media_time.work(lambda: run_video(
            Path(resolved), request.mode, query=request.question, options=options,
            providers=self._provider(request, resolved),
        ), media_mode=request.mode, reserve_seconds=reserve)
        coverage = observation.coverage
        if not any(unit.get("status") == "ok" and unit.get("text") for unit in observation.units):
            action_limit = coverage.get("media_action_limit_reached")
            if action_limit or coverage.get("media_budget_exhausted"):
                return {"mode": request.mode, "frames": [], "coverage": coverage, "warnings": [
                    "Sparse time allowance spent; media time remains for refinement."
                    if action_limit else "Shared media budget exhausted."]}
            self._raise_provider_error(observation.units)
        self.run.video_inspection_calls += 1
        self.run.video_budget.record_pass(request.source_id, resolved, request.mode)
        self.run.video_inspection_frames += len(observation.units)
        return observation_result(
            observation, source_id=request.source_id, path=str(resolved),
            version=self.run.app._content_hash(Path(resolved)),
        )

    def _options(self, request, available):
        """Choose sampling and limits.

        A sparse pass covers the whole timeline at a low rate and resolution;
        the closer passes cover one interval in more detail.
        """
        from portable_file_parser.tools import ToolLimits, ToolOptions

        seconds = max(.001, min(max(1, self.run.deadline - self.run.clock()), available))
        start = float(request.start or 0)
        if request.mode == "sparse":
            return ToolOptions(
                fps=SPARSE_VIDEO_FPS, max_image_resolution=SPARSE_VIDEO_MAX_IMAGE_EDGE,
                start=start, window_seconds=10.0,
                limits=replace(
                    ToolLimits(), max_frames=SPARSE_VIDEO_MAX_FRAMES, max_units=SPARSE_VIDEO_MAX_FRAMES,
                    max_calls=SPARSE_VIDEO_MAX_FRAMES, max_image_pixels=SPARSE_VIDEO_MAX_IMAGE_PIXELS,
                    max_selected_seconds=SPARSE_VIDEO_MAX_SECONDS, timeout_seconds=seconds),
            )
        fps = 1.0
        if request.count is not None and request.end is not None and request.end > start:
            # Sampling is rate-based: spread the requested frames over the interval.
            fps = max(0.01, request.count / (float(request.end) - start))
        return ToolOptions(
            query=request.question, fps=fps, max_image_resolution=768,
            start=start, end=request.end,
            window_seconds=SPARSE_VIDEO_SEGMENT_SECONDS if request.mode == "query" else 10.0,
            limits=replace(
                ToolLimits(), max_frames=VIDEO_REFINEMENT_MAX_FRAMES, max_units=VIDEO_REFINEMENT_MAX_FRAMES,
                max_calls=VIDEO_REFINEMENT_MAX_FRAMES, max_image_pixels=VIDEO_REFINEMENT_MAX_IMAGE_PIXELS,
                timeout_seconds=seconds),
        )

    def _provider(self, request, resolved):
        from filemem.runs.media_progress import MediaProgress

        # MinerU reads documents only, so frames always go to the main model.
        settings = {**self.run.settings, "models.vision.backend": "main", "models.answering.vision": True}
        provider = FileMemVisionProviders(
            self.run.app.vision_gateway, settings,
            lambda *_args, **_kwargs: self.run.authorize_send(),
            lambda: (self.run.check(rehash=True), self.run.media_time.check()), {},
            usage_recorder=self.run.media_time.usage_recorder(
                "vision", request.source_id, resolved, settings),
            trace_recorder=self.run.tracing.content,
        )
        provider.media_progress = MediaProgress(
            self.run, request.source_id, resolved, request.producer, request.mode,
            query_hash=request.key, context=request.context)
        provider.check_schedule = self.run.media_time.check
        provider.check_completed = self.run.check
        provider.video_frame = self.run.video_decoding.decode_frame
        provider.probe_media = self.run.video_decoding.probe
        return provider

    @staticmethod
    def _raise_provider_error(units):
        """Raise the original error of a pass in which every unit failed.

        The runner keeps errors per unit so that later batches can still be
        used. Without this, a provider failure would look like an empty video.
        """
        for unit in units:
            error = unit.get("error") if isinstance(unit, dict) else None
            if isinstance(error, dict) and error.get("code") in MEDIA_INSPECTION_FAILURES:
                exit_code = error.get("exit_code")
                raise FileMemError(
                    str(error.get("message") or "Video perception failed.")[:1000],
                    error["code"], exit_code if type(exit_code) is int else 1,
                )
