"""Per-file extraction for one indexing pass: parsers, media and model observations."""

import hashlib
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from filemem.errors import FileMemError
from filemem.ingestion.diagnostics import diagnostic
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES, TextExtraction, normalize_layout_spaces, extract, extract_binary, extract_portable_snapshot
from filemem.ingestion.media import video as video_media
from filemem.ingestion.capabilities import CAPABILITIES, MAX_VIDEO_BYTES
from filemem.ingestion.speech.audio import MAX_AUDIO_BYTES
from filemem.ingestion.media.image import caption_extraction, probe_extraction, probe as probe_image
from filemem.prompts import content as prompt_content
from filemem.core.security import read_text, read_bytes, hash_file, MAX_PDF_BYTES, media_signature_from_fd, open_source
from filemem.app.limits import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, MAX_VISION_CALLS, VIDEO_PROBE_PREFIX
from filemem.app.support import digest


def make_file_extractor(app, *, _usage_parent, audio_lock, audio_settings, check_copy, job_id, metadata_files, run_audio_asr, source, video_audio_on, vision_lock, vision_on, vision_state):
    """Return the per-file extraction step bound to one source pass."""
    def extract_file(path, info):
        try:
            # Content may override a wrong or absent extension.
            kind = app._extraction_kind(path)
            effective = (
                path if kind == path.suffix.lower() else path.with_suffix(kind)
            )
            if kind in AUDIO_SUFFIXES:
                if audio_settings["ingestion.audio.mode"] == "off":
                    raise FileMemError(
                        "Audio processing is off; configure ingestion.audio.mode.",
                        "parser_audio_disabled",
                        6,
                    )
                with audio_lock, tempfile.TemporaryFile() as snapshot:
                    content_hash = hash_file(
                        path,
                        destination=snapshot,
                        max_bytes=MAX_AUDIO_BYTES,
                        check=check_copy,
                    )
                    snapshot.flush()
                    snapshot.seek(0)
                    extraction = run_audio_asr(
                        snapshot, path, info, content_hash, MAX_AUDIO_BYTES
                    )
            elif kind == ".pdf":
                with tempfile.TemporaryFile() as snapshot:
                    content_hash = hash_file(
                        path,
                        destination=snapshot,
                        max_bytes=MAX_PDF_BYTES,
                        check=check_copy,
                    )
                    snapshot.flush()
                    snapshot.seek(0)
                    if audio_settings.get("ingestion.parser_backend") == "portable":
                        extraction = extract_portable_snapshot(
                            effective,
                            snapshot.read(),
                            metadata_files=app._metadata_parser_paths(metadata_files),
                        )
                    else:
                        extraction = extract_binary(effective, snapshot)
            elif kind in VIDEO_SUFFIXES:
                with open_source(path) as (fd, media):
                    content_hash = media_signature_from_fd(
                        fd, media, check=check_copy
                    )
                    if media.st_size <= MAX_VIDEO_BYTES:
                        reader = os.fdopen(os.dup(fd), "rb")
                        try:
                            probed = extract_binary(effective, reader)
                        finally:
                            reader.close()
                    else:
                        # Large file: probe a bounded prefix only, never copy.
                        prefix = os.pread(fd, VIDEO_PROBE_PREFIX, 0)
                        try:
                            probed = extract_binary(effective, prefix)
                        except FileMemError as exc:
                            if exc.code in {
                                "cancelled",
                                "state_changed",
                            }:
                                raise
                            container = kind.lstrip(".")
                            capability = CAPABILITIES[container]
                            body = (
                                f"container: {container}\n"
                                "structure: beyond bounded probe prefix"
                            )
                            probed = TextExtraction(
                                f"[video]\n{body}",
                                "builtin." + container,
                                capability.version,
                                capability.media_type,
                                "extracted_line",
                                ({"locator": "video", "text": body},),
                                (),
                                (
                                    "Video structure is beyond the bounded "
                                    "probe prefix; duration and track detail "
                                    "were not read.",
                                ),
                                (),
                            )
                    segments = list(probed.segments)
                    annotations = list(probed.annotations)
                    warnings = list(probed.warnings)
                    tracks = [
                        track
                        for annotation in annotations
                        if annotation.get("kind") == "video_probe"
                        for track in annotation.get("tracks", [])
                    ]
                    subtitle_tracks = [
                        track
                        for track in tracks
                        if track.get("type") == "subtitle"
                    ]
                    has_audio_track = any(
                        track.get("type") == "audio" for track in tracks
                    )
                    audio_track_duration = max(
                        (
                            float(track["duration_seconds"])
                            for track in tracks
                            if track.get("type") == "audio"
                            and isinstance(track.get("duration_seconds"), (int, float))
                            and track["duration_seconds"] > 0
                        ),
                        default=0.0,
                    )
                    decoder = video_media.decoder_path(
                        audio_settings.get(
                            "ingestion.video.ffmpeg_path", ""
                        )
                    )
                    transcript = None
                    if decoder is not None:
                        os.lseek(fd, 0, os.SEEK_SET)
                        for index in range(len(subtitle_tracks)):
                            try:
                                found = video_media.subtitles(
                                    decoder,
                                    fd,
                                    index,
                                    check_copy,
                                )
                            except FileMemError as exc:
                                if exc.code in {
                                    "cancelled",
                                    "state_changed",
                                }:
                                    raise
                                warnings.append(
                                    f"subtitle stream {index}: {exc.code}"
                                )
                                continue
                            segments.extend(found)
                        if has_audio_track and video_audio_on:
                            with audio_lock, tempfile.TemporaryFile() as wav:
                                os.lseek(fd, 0, os.SEEK_SET)
                                written = video_media.audio_wav(
                                    decoder,
                                    fd,
                                    wav,
                                    check_copy,
                                )
                                if written:
                                    if audio_track_duration > video_media.AUDIO_DECODE_SECONDS:
                                        warnings.append(
                                            "Embedded video audio indexing covered only the first "
                                            f"{video_media.AUDIO_DECODE_SECONDS} seconds; use the "
                                            "sparse-video route for full-timeline VAD/ASR."
                                        )
                                    wav.seek(0)
                                    try:
                                        transcript = run_audio_asr(
                                            wav,
                                            path,
                                            info,
                                            content_hash,
                                            MAX_VIDEO_BYTES,
                                        )
                                    except FileMemError as exc:
                                        if exc.code in {
                                            "cancelled",
                                            "state_changed",
                                        }:
                                            raise
                                        # Video R1 (container, tracks,
                                        # subtitles and timestamps) is
                                        # still valid when optional
                                        # audio transcription fails.
                                        # Preserve the gap as a warning
                                        # rather than marking the
                                        # entire video unreadable.
                                        warnings.append(
                                            f"audio transcript unavailable: {exc.code}"
                                        )
                    else:
                        warnings.append(
                            "No external decoder (ffmpeg) is available; "
                            "video structure was indexed without subtitle "
                            "or audio text."
                        )
                    source_extraction = (
                        transcript if transcript is not None else probed
                    )
                    if transcript is not None:
                        segments.extend(transcript.segments)
                        annotations.extend(transcript.annotations)
                        warnings.extend(transcript.warnings)
                    extraction = TextExtraction(
                        "\n".join(
                            f"[{item['locator']}]\n{item['text']}"
                            for item in segments
                            if str(item.get("text", "")).strip()
                        ),
                        source_extraction.extractor,
                        source_extraction.extractor_version,
                        source_extraction.media_type,
                        source_extraction.locator_kind,
                        tuple(segments),
                        tuple(annotations),
                        tuple(warnings),
                        probed.notices,
                    )
            elif kind.lstrip(".") in CAPABILITIES:
                capability = CAPABILITIES[kind.lstrip(".")]
                with tempfile.TemporaryFile() as snapshot:
                    content_hash = hash_file(
                        path,
                        destination=snapshot,
                        max_bytes=capability.max_input_bytes,
                        check=check_copy,
                    )
                    snapshot.flush()
                    snapshot.seek(0)
                    if audio_settings.get("ingestion.parser_backend") == "portable":
                        extraction = extract_portable_snapshot(
                            effective,
                            snapshot.read(),
                            metadata_files=app._metadata_parser_paths(metadata_files),
                        )
                    else:
                        extraction = extract_binary(effective, snapshot)
            elif kind in IMAGE_SUFFIXES:
                with tempfile.TemporaryFile() as snapshot:
                    content_hash = hash_file(
                        path,
                        destination=snapshot,
                        max_bytes=MAX_IMAGE_BYTES,
                        check=check_copy,
                    )
                    snapshot.flush()
                    snapshot.seek(0)
                    data = snapshot.read(MAX_IMAGE_BYTES)
                probed = probe_image(data)
                visual_limit = bool(
                    probed["width"]
                    and probed["height"]
                    and probed["width"] * probed["height"] > MAX_IMAGE_PIXELS
                )
                probed_layer = probe_extraction(
                    path, data, size_bytes=info.st_size
                )
                if visual_limit:
                    probed_layer = replace(
                        probed_layer,
                        warnings=(*probed_layer.warnings,
                                   "Visual caption unavailable: image exceeds pixel limit."),
                    )
                if visual_limit or not vision_on or probed["format"] is None:
                    extraction = probed_layer
                else:
                    with vision_lock:
                        vision_deadline = time.monotonic() + 180

                        def check_vision():
                            check_copy()
                            if time.monotonic() >= vision_deadline:
                                raise FileMemError(
                                    "Vision extraction exceeded 180 seconds.",
                                    "parser_vision_timeout",
                                    1,
                                )

                        @contextmanager
                        def authorize_vision(started):
                            with app.lock:
                                check_vision()
                                if not app._allowed(
                                    path, app._source(source["id"])
                                ) or identity(safe_stat(path)) != identity(info):
                                    raise FileMemError(
                                        "Image source changed or was denied.",
                                        "permission_denied",
                                        4,
                                    )
                                app._authorize_vision(
                                    source["id"], audio_settings
                                )
                                if started:
                                    if vision_state["calls"] >= MAX_VISION_CALLS:
                                        raise FileMemError(
                                            f"Index operation reached {MAX_VISION_CALLS} vision requests.",
                                            "parser_vision_limit",
                                            1,
                                        )
                                    if (
                                        hash_file(path, max_bytes=MAX_IMAGE_BYTES)
                                        != content_hash
                                    ):
                                        raise FileMemError(
                                            "Image changed before upload.",
                                            "state_changed",
                                            4,
                                        )
                                    if job_id is not None:
                                        with app.store.db:
                                            app.store.db.execute(
                                                "INSERT OR IGNORE INTO job_external_calls VALUES(?)",
                                                (job_id,),
                                            )
                                    vision_state["calls"] += 1
                                yield

                        with authorize_vision(False):
                            pass
                        vision_usage = {}
                        vision_started = time.monotonic()
                        recorder = app._processing_usage_recorder(
                            "vision", source["id"], path, audio_settings, job_id=job_id,
                            detail={"stage": "build", "tool": "index_image", "parent_usage_id": _usage_parent})
                        description = None
                        try:
                            with recorder.attempt(vision_usage, inputs=[data], prompt=prompt_content("vision")):
                                description, blocks = app.vision_gateway.describe(
                                    audio_settings, data, probed["media_type"], prompt_content("vision"),
                                    authorize_vision, check_vision, vision_usage,
                                )
                        finally:
                            recorder(
                                started_at=vision_started,
                                duration_ms=(
                                    time.monotonic() - vision_started
                                )
                                * 1000,
                                request_bytes=len(data),
                                response_bytes=(
                                    len(description)
                                    if isinstance(description, str)
                                    else None
                                ),
                                usage=vision_usage,
                            )
                        extraction = caption_extraction(
                            probed["media_type"],
                            probed_layer.segments[0]["text"],
                            description,
                            blocks,
                            model=", ".join(
                                value
                                for value in (
                                    audio_settings.get("models.vision.backend"),
                                    audio_settings.get("models.vision.model")
                                    or audio_settings.get("models.answering.model"),
                                )
                                if value
                            )
                            or "vision",
                        )
            elif kind in {".csv", ".json"} and audio_settings.get("ingestion.parser_backend") == "portable":
                data = read_bytes(path)
                check_copy()
                content_hash = hashlib.sha256(data).hexdigest()
                extraction = extract_portable_snapshot(
                    effective, data,
                    metadata_files=app._metadata_parser_paths(metadata_files),
                )
            else:
                text = read_text(path)
                content_hash = digest(text)
                extraction = extract(path, text)
            extraction = normalize_layout_spaces(extraction)
            text = extraction.text
            if identity(safe_stat(path)) != identity(info):
                raise FileMemError("File changed during extraction.")
            return ("ready", content_hash, extraction, text)
        except (OSError, UnicodeError, FileMemError) as exc:
            if isinstance(exc, FileMemError) and exc.code in {
                "cancelled",
                "state_changed",
            }:
                raise
            reason = (
                exc.code
                if isinstance(exc, FileMemError) and exc.code.startswith("parser")
                else "unreadable_changed_or_oversized"
            )
            return ("failed", reason, diagnostic(reason))

    return extract_file
