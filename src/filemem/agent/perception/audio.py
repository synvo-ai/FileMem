"""Voice detection and transcription of one audio file."""

import json
import math
import re
from dataclasses import replace
from pathlib import Path

from filemem.agent.perception.timed_units import timed_observation
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.ingestion import AUDIO_SUFFIXES, VIDEO_SUFFIXES
from filemem.ingestion.portable.media import (
    FileMemAudioProviders,
    run_audio_transcription,
    run_audio_vad,
    transcript_result,
)


class AudioTranscription(RunService):
    """Voice detection and transcription of one audio file."""

    def transcribe(self, call):
        """Run full-stream facade audio transcription through portable tools."""
        args = self.run.media_time.parse_facade_file_args(call, "Audio")
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        suffix = Path(resolved).suffix.lower()
        is_video = suffix in VIDEO_SUFFIXES
        if suffix not in AUDIO_SUFFIXES and not is_video:
            raise FileMemError(
                "transcribe_audio supports only indexed audio or video files.",
                "invalid_tool", 2,
            )
        if self.run.settings.get("models.asr.backend") == "off":
            # A configuration without ASR is a recoverable tool result, not a
            # run failure: the agent can still use subtitles, text or captions.
            return {"error": {
                "code": "parser_audio_disabled",
                "message": "Speech transcription is off in this configuration; use subtitles, "
                           "extracted text or video captions instead. Do not retry transcribe_audio.",
            }}
        # A selected video's speech is the same full-timeline VAD+ASR route
        # over its first audio stream (bounded ffmpeg range decode, no shell,
        # no new grant); its observations stay bound to the video path and
        # share the linked sparse-video producer so both routes reuse them.
        producer = "builtin.asr.portable.video" if is_video else "builtin.asr.portable"
        stored = self.stored(args["source_id"], resolved, producer)
        if stored is not None:
            return stored
        self.authorize(args["source_id"])
        if not is_video:
            duration = self._audio_duration_from_evidence(resolved, args["source_id"])
            if duration is None:
                raise FileMemError(
                    "Cannot preflight full-stream audio: duration inventory is unavailable. Reindex metadata first.",
                    "media_preflight_unavailable", 2,
                )
        # Run bounded local VAD first.  Full-file duration is not speech
        # duration: ASR admission uses the actual coalesced chunks below.
        self.run.check(rehash=True)
        observation = self._run_transcription(
            Path(resolved), self.full_file_options(), source_id=args["source_id"],
        )
        payload = transcript_result(observation)
        if is_video and not payload.get("observations"):
            if any("no audio stream" in str(w).casefold()
                   for w in [*payload.get("warnings", []), *[
                       str((u.get("error") or {}).get("message", ""))
                       for u in observation.units if isinstance(u, dict)]]):
                # Recoverable receipt: nothing is registered or cited.
                return {"mode": "audio", "status": "no_audio_stream", "query": None,
                        "coverage": {"audio_stream": False}, "observations": [],
                        "warnings": ["This video has no audio stream, so there is no speech to transcribe. "
                                     "Use caption_video_sparse for its visual content."],
                        "next_action": "Do not retry transcribe_audio on this video."}
            return payload
        return self.run.observation_store.register(
            args["source_id"], resolved, payload, producer
        )

    def stored(self, source_id, resolved, producer):
        """Register and return a complete earlier result, or None."""
        manifest = self.run.app.reusable_observation_manifest(
            source_id, resolved, "audio", producer=producer,
            processing_fingerprint=self.run.observation_identity.run_fingerprint(producer, "audio"),
        )
        units = self.run.app.reusable_observation_units(manifest) if manifest is not None else []
        if not units:
            return None
        return self.run.observation_store.register(
            source_id, resolved,
            {"mode": "audio", "status": manifest.get("status", "ok"), "query": None,
             "coverage": manifest["coverage"],
             "warnings": manifest["warnings"],
             "observations": [timed_observation(unit) for unit in units]},
            producer,
        )

    def authorize(self, source_id):
        """Check that audio of this source may be transcribed."""
        if self.run.settings.get("models.asr.backend") != "builtin":
            self.run.app._authorize_disclosure(
                self.run.settings,
                [*self.run.lineage.values(), *self.run.filesystem.observations.values(),
                 *self.run.observations.values()],
                self.run.used_memory,
            )
        self.run.app._authorize_audio(source_id, self.run.settings)

    def full_file_options(self):
        """Limits for a whole recording.

        The portable defaults stop at 10 minutes and 128 units, which would cut
        long recordings. The run deadline still applies.
        """
        from portable_file_parser.tools import ToolLimits, ToolOptions

        return ToolOptions(limits=replace(
            ToolLimits(), max_audio_seconds=7200, max_selected_seconds=7200,
            max_units=512, max_calls=512,
            timeout_seconds=max(1, self.run.deadline - self.run.clock())))

    def _admit_audio_asr(self, source_id, path, chunk_count, concurrency):
        """Admit a chronological speech prefix after VAD, never raise budgets."""
        from portable_file_parser.tools.contracts import ASRAdmission
        self.run.check(rehash=True)
        if type(chunk_count) is not int or chunk_count < 0 or type(concurrency) is not int or not 1 <= concurrency <= 4:
            raise ValueError("invalid post-VAD ASR plan")
        seconds = self.run.media_time.asr_latency(source_id, path)
        remaining = self.run.media_time.media_remaining()
        if self.run._media_active_deadline is not None:
            remaining = min(remaining, max(0.0, self.run._media_active_deadline - self.run.clock()))
        waves = math.floor(remaining / seconds)
        allowed = min(chunk_count, waves * concurrency)
        return ASRAdmission(allowed, seconds, remaining,
                            "same-source-successful-median-or-8s-fallback")

    def _run_transcription(self, path, options, *, settings=None, source_id):
        """Route builtin ASR to the isolated local worker; API ASR stays remote."""
        provider_settings = dict(settings or self.run.settings)

        def authorized_send(*_args, **_kwargs):
            return self.run.authorize_send()

        # Live access is rechecked before each VAD/ASR call and before commit.
        # Whisper calls its worker callback for every decoder token, so use the
        # application control check there to preserve deadline, cancellation
        # and state-revision checks without rescanning every evidence item.
        def check():
            with self.run.app.lock:
                self.run.check()
                self.run.media_time.check()
        local_asr = None
        if provider_settings.get("models.asr.backend") == "builtin":
            local_asr = self.run.app.asr_pool.client(provider_settings, self.run.media_time.check)
        provider = FileMemAudioProviders(
            self.run.app.audio_gateway, provider_settings, authorized_send,
            check, {}, local_asr=local_asr,
            usage_recorder=self.run.media_time.usage_recorder(
                "asr", source_id, path, provider_settings,
            ),
        )
        from filemem.runs.media_progress import MediaProgress
        producer = ("builtin.asr.portable.video" if Path(path).suffix.lower() in VIDEO_SUFFIXES
                    else "builtin.asr.portable")
        provider.media_progress = MediaProgress(self.run, source_id, path, producer, "audio")
        provider.check_schedule = self.run.media_time.check
        provider.check_completed = self.run.check
        provider.request_seconds_remaining = lambda: max(.001, min(
            self.run.media_time.media_remaining(),
            (self.run._media_active_deadline - self.run.clock()) if self.run._media_active_deadline is not None else 60))
        provider.probe_media = self.run.video_decoding.probe
        provider.admit_asr = lambda chunk_count, concurrency: self._admit_audio_asr(
            source_id, path, chunk_count, concurrency,
        )
        def transcribe_audio():
            observation = run_audio_transcription(
                path, options=replace(options, limits=replace(options.limits,
                    timeout_seconds=max(.001, min(options.limits.timeout_seconds, self.run.media_time.media_remaining())))),
                providers=provider,
            )
            if provider.last_provenance:
                observation = replace(
                    observation,
                    coverage={**observation.coverage,
                              "asr_runtime": provider.last_provenance},
                )
            return observation
        return self.run.media_time.work(transcribe_audio, media_mode="audio")

    def _run_voice_detection(self, path, options, *, settings=None, source_id):
        """Run the portable local VAD route without constructing an ASR worker."""
        provider_settings = dict(settings or self.run.settings)

        def unauthorized_send(*_args, **_kwargs):
            raise FileMemError("VAD-only processing must not dispatch an ASR request.",
                             "parser_audio_disabled", 6)

        provider = FileMemAudioProviders(
            self.run.app.audio_gateway, provider_settings, unauthorized_send,
            self.run.check, {}, local_asr=None,
            usage_recorder=self.run.media_time.usage_recorder("asr", source_id, path, provider_settings),
        )
        provider.probe_media = self.run.video_decoding.probe
        provider.check_schedule = self.run.media_time.check
        options = replace(options, limits=replace(options.limits,
            timeout_seconds=max(.001, min(options.limits.timeout_seconds, self.run.media_time.media_remaining()))))
        return self.run.media_time.work(lambda: run_audio_vad(path, options=options, providers=provider), media_mode="audio")

    def _audio_duration_from_evidence(self, path, source_id):
        for item in self.run.evidence.values():
            if Path(item.path) == Path(path):
                match = re.search(
                    r"\bduration_seconds:\s*([0-9]+(?:\.[0-9]+)?)",
                    item.text or "", re.I,
                )
                if match:
                    duration = float(match.group(1))
                    if math.isfinite(duration) and duration > 0:
                        return duration
        rows = self.run.app.store.db.execute(
            "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
            (source_id, str(path)),
        ).fetchall()
        for row in rows:
            try:
                duration = json.loads(row["metadata"]).get("duration_seconds")
            except (TypeError, ValueError):
                continue
            if isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0:
                return float(duration)
        return None
