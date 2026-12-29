"""Bounded audio worker and timestamped extraction, independent of agent tools."""

import io
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import nullcontext

from filemem.errors import FileMemError
from filemem.ingestion import TextExtraction

MAX_AUDIO_BYTES = 128 * 1024 * 1024
RATE = 16000
ASR_CLIP_SECONDS = 30
VAD_MERGE_GAP_SECONDS = 0.5
MEDIA_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg"}


def merge_speech_regions(regions, *, sample_rate=RATE, gap_seconds=VAD_MERGE_GAP_SECONDS,
                         max_seconds=ASR_CLIP_SECONDS):
    """Coalesce nearby full-file VAD regions, then split only at ASR's hard cap."""
    ordered = sorted((int(start), int(end)) for start, end in regions if end > start)
    merged = []
    gap = int(sample_rate * gap_seconds)
    for start, end in ordered:
        if not merged or start - merged[-1][1] > gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    chunks = []
    limit = int(sample_rate * max_seconds)
    for start, end in merged:
        while start < end:
            stop = min(end, start + limit)
            chunks.append([start, stop])
            start = stop
    return chunks


def checkpoint_path(override=""):
    """Empty persisted settings select the package asset, never a download."""
    return override or str(Path(__file__).parents[1] / "assets" / "silero_vad.onnx")


def detect(snapshot, pcm, checkpoint, check):
    if sys.platform != "linux":
        raise FileMemError("Audio requires Linux, libseccomp and the audio extra.", "parser_audio_setup", 6)
    checkpoint = checkpoint_path(checkpoint)
    if os.fstat(snapshot.fileno()).st_size > MAX_AUDIO_BYTES:
        raise FileMemError("Audio input exceeds 128 MiB.", "parser_audio_limit", 1)
    # The worker reads these descriptors directly. A BufferedRandom file can
    # report position 0 while retaining a stale kernel offset after small
    # header writes (for example, video.audio_wav's RIFF repair), so flush
    # before rewinding and handing the descriptor to the child.
    snapshot.flush()
    snapshot.seek(0)
    pcm.flush()
    pcm.seek(0)
    deadline = time.monotonic() + 1800
    with tempfile.TemporaryDirectory(prefix="filemem-audio-") as working, subprocess.Popen(
        [sys.executable, "-I", "-B", str(Path(__file__).parents[1] / "sandbox" / "audio_worker.py"), checkpoint, str(pcm.fileno())],
        stdin=snapshot, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=working,
        pass_fds=(pcm.fileno(),), env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    ) as process:
        output = bytearray()
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    check()
                    if time.monotonic() >= deadline:
                        raise FileMemError("Audio worker exceeded 1800 seconds.", "parser_audio_timeout", 1)
                    if not selector.select(0.1):
                        continue
                    block = os.read(process.stdout.fileno(), 65536)
                    if not block:
                        break
                    output.extend(block)
                    if len(output) > 65536:
                        raise ValueError()
            if process.wait(timeout=max(0.1, deadline - time.monotonic())):
                raise FileMemError("Audio worker failed: check audio extra, pinned Silero checkpoint, isolation and supported PCM16 WAV/MP3 input (WAV sample rates 8–96 kHz; see audio guide).", "parser_audio_worker", 1)
            result = json.loads(output)
            samples = result["samples"]
            if type(samples) is not int or not 0 < samples <= RATE * 3600 or result["sample_rate"] != RATE:
                raise ValueError()
            if (os.fstat(pcm.fileno()).st_size != samples * 2
                    or len(result["regions"]) > 2048):
                raise ValueError()
            previous = 0
            for start, end in result["regions"]:
                if type(start) is not int or type(end) is not int or not previous <= start < end <= samples:
                    raise ValueError()
                previous = end
            check()
            return result
        except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            raise FileMemError("Invalid audio worker output.", "parser_audio_worker", 1) from exc
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def extract_audio(snapshot, settings, check, transcribe, detector=detect, *, stage_recorder=None):
    mode = settings["ingestion.audio.mode"]
    if mode == "off":
        raise FileMemError("Audio processing is off; configure ingestion.audio.mode.", "parser_audio_disabled", 6)
    segments = []
    notices = ["VAD may omit speech. ASR text, when present, is an unverified model observation; timestamps are clip bounds, not word alignment."]
    warnings = []
    deadline = time.monotonic() + 3600

    def checked():
        check()
        if time.monotonic() >= deadline:
            raise FileMemError("Audio extraction exceeded its 3600-second budget.", "parser_audio_timeout", 1)

    with tempfile.TemporaryFile() as pcm:
        with (stage_recorder("audio_decode_vad") if stage_recorder else nullcontext()):
            result = detector(snapshot, pcm, settings["ingestion.audio.vad_model_path"], checked)
        annotation = {"kind": "audio_processing", "vad": result, "mode": mode}
        if mode == "transcribe":
            local = settings.get("models.asr.backend") == "builtin"
            annotation.update({"asr_backend": "builtin" if local else "api",
                               "asr_model": "builtin.whisper-tiny" if local else settings["models.asr.model"],
                               "asr_destination": None if local else settings["models.asr.base_url"], "local_calls": 0,
                               "asr_requests": 0, "uploaded_samples": 0})
            total = 0
            raw_regions = list(result["regions"])
            merged_regions = merge_speech_regions(raw_regions)
            annotation["vad"]["raw_regions"] = raw_regions
            annotation["vad"]["regions"] = merged_regions
            annotation["vad"]["merge_gap_seconds"] = VAD_MERGE_GAP_SECONDS
            for start, end in merged_regions:
                # Preserve the 30-second model-input boundary independently of
                # the decoder's output-token ceiling. A dense or looping clip
                # may still hit that ceiling; retain explicit gaps below.
                for offset in range(start, end, RATE * ASR_CLIP_SECONDS):
                    checked()
                    stop = min(end, offset + RATE * ASR_CLIP_SECONDS)
                    pcm.seek(offset * 2)
                    raw = pcm.read((stop - offset) * 2)
                    if len(raw) != (stop - offset) * 2:
                        raise FileMemError("Audio snapshot is incomplete.", "parser_audio_worker", 1)
                    clip = io.BytesIO()
                    with wave.open(clip, "wb") as audio:
                        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                        audio.writeframes(raw)
                    try:
                        text = transcribe(clip.getvalue())
                    except FileMemError as exc:
                        # A dense clip can hit the decoder token ceiling even
                        # after bounded chunking. Preserve other successful
                        # clips and publish an explicit coverage warning; a
                        # file with no successful clips still fails below.
                        if exc.code not in {"parser_audio_limit", "parser_local_asr_worker"}:
                            raise
                        warnings.append(
                            f"ASR clip {offset / RATE:.3f}-{stop / RATE:.3f}s was skipped: {exc.code}."
                        )
                        continue
                    if local:
                        annotation["local_calls"] += 1
                        annotation["local_asr"] = text["provenance"]
                        annotation["asr_model"] = text["provenance"].get("model", annotation["asr_model"])
                        windows = text.get("split_windows")
                        if windows:
                            annotation["local_split_clips"] = annotation.get("local_split_clips", 0) + 1
                            warnings.append(
                                f"ASR clip {offset / RATE:.3f}-{stop / RATE:.3f}s reached the decoder token "
                                f"ceiling and was transcribed as {windows} sub-windows; words at the "
                                "cut points may be split or missing."
                            )
                        text = text["text"]
                    else:
                        annotation["asr_requests"] += 1
                        annotation["uploaded_samples"] += stop - offset
                    checked()
                    total += len(text.encode("utf-8"))
                    if total > 512 * 1024:
                        raise FileMemError("Transcript exceeded 512 KiB.", "parser_audio_limit", 1)
                    if text.strip():
                        segments.append({"locator": f"time:{offset / RATE:.3f}-{stop / RATE:.3f}s", "text": text,
                                         "start_sample": offset, "end_sample": stop, "sample_rate": RATE})
        else:
            warnings.append("VAD-only mode: speech intervals stored as annotations; no transcription or provider calls.")
        if not result["regions"]:
            warnings.append("No speech detected; this is not proof that the recording contains no speech.")
        elif mode == "transcribe" and not segments:
            warnings.append(
                "Speech regions were detected but ASR returned no text; transcript coverage is unavailable."
            )
    return TextExtraction(
        "\n".join(f"[{s['locator']}]\n{s['text']}" for s in segments),
        "builtin.silero_asr", "5", MEDIA_TYPES.get(result.get("source_format"), "audio/wav"),
        "extracted_line", tuple(segments), (annotation,), tuple(warnings), tuple(notices),
    )
