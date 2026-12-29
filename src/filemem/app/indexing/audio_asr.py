"""Bounded audio transcription for one indexing pass."""

import time
from contextlib import contextmanager, ExitStack
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion.speech.audio import extract_audio
from filemem.core.security import hash_file
from filemem.app.limits import MAX_ASR_CALLS


def make_audio_asr(app, *, _usage_parent, audio_settings, audio_state, check, check_copy, job_id, source):
    """Return the ASR step bound to one source pass and its audio grants."""
    def run_audio_asr(audio_snapshot, path, info, content_hash, max_bytes):
        mode = audio_settings["ingestion.audio.mode"]
        if mode == "off":
            raise FileMemError(
                "Audio processing is off; configure ingestion.audio.mode.",
                "parser_audio_disabled",
                6,
            )
        if mode == "transcribe":
            with app.lock:
                check()
                app._authorize_audio(source["id"], audio_settings)
        # A full-file VAD pass and its bounded ASR clips may cover
        # up to one hour of source audio. Keep cancellation and
        # per-file processing bounded while allowing that pass to
        # finish instead of stopping at the former ten-minute cap.
        audio_deadline = time.monotonic() + 3600

        def check_audio():
            check_copy()
            if time.monotonic() >= audio_deadline:
                raise FileMemError(
                    "Audio extraction exceeded 3600 seconds.",
                    "parser_audio_timeout",
                    1,
                )

        with ExitStack() as local_stack:
            local_asr = None
            if (
                mode == "transcribe"
                and audio_settings["models.asr.backend"] == "builtin"
            ):
                local_asr = local_stack.enter_context(
                    app.asr_pool.lease(audio_settings, check_copy)
                )
                local_asr.check = check_audio

            @contextmanager
            def authorize_audio(started):
                with app.lock:
                    check_audio()
                    if not app._allowed(
                        path, app._source(source["id"])
                    ) or identity(safe_stat(path)) != identity(info):
                        raise FileMemError(
                            "Audio source changed or was denied.",
                            "permission_denied",
                            4,
                        )
                    app._authorize_audio(source["id"], audio_settings)
                    if started:
                        if audio_state["calls"] >= MAX_ASR_CALLS:
                            raise FileMemError(
                                f"Index operation reached {MAX_ASR_CALLS} ASR requests.",
                                "parser_audio_limit",
                                1,
                            )
                        if (
                            hash_file(path, max_bytes=max_bytes)
                            != content_hash
                        ):
                            raise FileMemError(
                                "Audio changed before upload.",
                                "state_changed",
                                4,
                            )
                        # Commit BEFORE HTTP headers/body, including ambiguous failures.
                        if job_id is not None:
                            with app.store.db:
                                app.store.db.execute(
                                    "INSERT OR IGNORE INTO job_external_calls VALUES(?)",
                                    (job_id,),
                                )
                        audio_state["calls"] += 1
                    yield

            def transcribe(wav):
                started = time.monotonic()
                usage = {}
                local = local_asr is not None
                result = None
                recorder = app._processing_usage_recorder(
                    "asr", source["id"], path, audio_settings, job_id=job_id,
                    detail={"stage": "build", "tool": "index_audio", "parent_usage_id": _usage_parent})
                try:
                    with recorder.attempt(usage, inputs=[wav]):
                        if local:
                            check_audio()
                            usage["cache_hit"] = False
                            result = local_asr.transcribe(wav)
                            usage["inference_performed"] = True
                            check_audio()
                        else:
                            result = app.audio_gateway.transcribe(
                                audio_settings, wav, authorize_audio, check_audio, usage)
                            usage["inference_performed"] = True
                finally:
                    text_bytes = None
                    if isinstance(result, dict) and isinstance(
                        result.get("text"), str
                    ):
                        text_bytes = len(result["text"].encode("utf-8"))
                    recorder(
                        started_at=started,
                        duration_ms=(time.monotonic() - started) * 1000,
                        request_bytes=len(wav),
                        response_bytes=text_bytes,
                        usage=usage,
                        detail={"local": local},
                    )
                return result

            if mode == "transcribe":
                with authorize_audio(False):
                    pass
            from filemem.runs.action_costs import record_local_stage
            return extract_audio(
                audio_snapshot, audio_settings, check_audio, transcribe,
                stage_recorder=lambda purpose: record_local_stage(
                    app, purpose=purpose, settings=audio_settings,
                    source_id=source["id"], path=path, job_id=job_id,
                    detail={"stage": "build", "parent_usage_id": _usage_parent}),
            )

    return run_audio_asr
