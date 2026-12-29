"""Bounded external-decoder adapter for video subtitles and audio.

The container probe (``formats.py``) needs no dependency. Decoding embedded
subtitle text or an audio track needs a real codec, so this module drives an
external ``ffmpeg`` process as a bounded, network-less helper reading an
application-owned snapshot descriptor. It is optional: when no decoder is
available, video files stay at the deterministic probe layer.

No frame/clip decoding lives here yet; it stays a design-only target.
"""

import os
import json
import math
import selectors
import shutil
import subprocess
import time

from filemem.errors import FileMemError

RATE = 16000
MAX_SUBTITLE_BYTES = 4 * 1024 * 1024
MAX_SUBTITLE_SEGMENTS = 5000
MAX_AUDIO_SECONDS = 600
# Leave headroom for codec/container rounding and the WAV header.  ffmpeg can
# emit a few samples beyond an exact ``-t 600`` boundary, which would otherwise
# trip MAX_AUDIO_BYTES even though the requested duration is bounded.
AUDIO_DECODE_SECONDS = MAX_AUDIO_SECONDS - 1
MAX_AUDIO_BYTES = RATE * 2 * MAX_AUDIO_SECONDS + 44
DECODER_DEADLINE = 300
MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_FRAME_EDGE = 1280
MAX_FRAMES = 8
MAX_VIDEO_SECONDS = 24 * 3600
# Frame-density bounds (frames per second) keep sampling from wasting compute.
MIN_FRAME_RATE = 0.5
MAX_FRAME_RATE = 2.0
DECODER_DEADLINE = 300
MAX_KEYFRAME_POINTS = 32
MAX_KEYFRAME_BYTES = 1024 * 1024
MAX_DURATION_BYTES = 4096
DURATION_PROBE_DEADLINE = 8


def decoder_path(configured=""):
    """Resolve an ffmpeg binary from settings, PATH, or an optional bundle."""
    if configured:
        return configured if os.path.exists(configured) else None
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ffprobe_path(configured=""):
    """Resolve the ffprobe companion used for bounded timestamp discovery."""
    if configured:
        candidate = os.path.join(os.path.dirname(configured), "ffprobe")
        if os.path.exists(candidate):
            return candidate
    return shutil.which("ffprobe")


def _capture(decoder, source_fd, arguments, *, check, deadline, limit, sink=None):
    """Run ffmpeg over the snapshot fd and return (returncode, data|byte count).

    Output is bounded by ``limit``; the process is killed on timeout or a
    cancelled/revoked run. Non-zero exit is returned, not raised, so callers can
    treat a missing stream as an absence rather than a hard failure.
    """
    process = subprocess.Popen(
        [
            decoder,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            f"/proc/self/fd/{source_fd}",
            *arguments,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        pass_fds=(source_fd,),
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
    )
    output = bytearray() if sink is None else None
    total = 0
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                check()
                if time.monotonic() >= deadline:
                    raise FileMemError(
                        "Video decoder exceeded its deadline.",
                        "parser_video_timeout",
                        1,
                    )
                if not selector.select(0.1):
                    continue
                block = os.read(process.stdout.fileno(), 65536)
                if not block:
                    break
                total += len(block)
                if total > limit:
                    raise FileMemError(
                        "Video decoder output exceeded its limit.",
                        "parser_video_limit",
                        1,
                    )
                if sink is None:
                    output.extend(block)
                else:
                    sink.write(block)
        returncode = process.wait(timeout=max(0.1, deadline - time.monotonic()))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return returncode, (bytes(output) if output is not None else total)


def _srt_time(value):
    # "HH:MM:SS,mmm"
    hours, minutes, rest = value.strip().split(":")
    seconds, milliseconds = rest.split(",")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(milliseconds) / 1000.0
    )


def parse_srt(data, index):
    """Parse SRT bytes into bounded native-locator segments."""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    segments = []
    for block in text.split("\n\n"):
        lines = [line for line in block.split("\n") if line.strip()]
        if len(lines) < 2 or "-->" not in lines[0 if "-->" in lines[0] else 1]:
            continue
        timing = lines[0] if "-->" in lines[0] else lines[1]
        body = lines[1 if "-->" in lines[0] else 2 :]
        try:
            start, stop = (part.strip() for part in timing.split("-->"))
            start_seconds, stop_seconds = _srt_time(start), _srt_time(stop)
        except (ValueError, IndexError):
            continue
        content = "\n".join(body).strip()
        if not content:
            continue
        segments.append(
            {
                "locator": f"subtitle:{index}:{start_seconds:.3f}-{stop_seconds:.3f}s",
                "text": content,
            }
        )
        if len(segments) >= MAX_SUBTITLE_SEGMENTS:
            break
    return segments


def subtitles(decoder, source_fd, index, check):
    """Extract one embedded subtitle stream as SRT segments (may be empty)."""
    deadline = time.monotonic() + DECODER_DEADLINE
    returncode, data = _capture(
        decoder,
        source_fd,
        ["-map", f"0:s:{index}", "-f", "srt", "-"],
        check=check,
        deadline=deadline,
        limit=MAX_SUBTITLE_BYTES,
    )
    if returncode != 0 or not data:
        return []
    return parse_srt(data, index)


def frame_jpeg(decoder, source_fd, seconds, check, *, max_edge=MAX_FRAME_EDGE):
    """Extract one bounded JPEG frame near ``seconds`` (keyframe preroll).

    Seeking is accurate (decode-then-seek), so the delivered frame reflects the
    requested time; only image bytes are returned and the frame width is bounded
    before upload.
    """
    deadline = time.monotonic() + DECODER_DEADLINE
    returncode, data = _capture(
        decoder,
        source_fd,
        [
            "-ss",
            f"{seconds:.3f}",
            "-frames:v",
            "1",
            "-vf",
            f"scale={max_edge}:-2",
            "-f",
            "image2",
            "-c:v",
            "mjpeg",
            "-q:v",
            "3",
            "-",
        ],
        check=check,
        deadline=deadline,
        limit=MAX_FRAME_BYTES,
    )
    if returncode != 0 or not data:
        return None
    return data


def _repair_streamed_wav_sizes(sink, written):
    """Repair RIFF/data lengths emitted as all-ones by ffmpeg's pipe muxer."""
    if written <= 44 or written >= 0xFFFFFFFF:
        raise FileMemError("Video decoder emitted an invalid WAV length.", "parser_video_audio", 1)
    sink.seek(0)
    riff = sink.read(12)
    if len(riff) != 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
        raise FileMemError("Video decoder emitted an invalid WAV header.", "parser_video_audio", 1)

    riff_size = int.from_bytes(riff[4:8], "little")
    if riff_size not in (0xFFFFFFFF, written - 8):
        raise FileMemError("Video decoder emitted an inconsistent RIFF length.", "parser_video_audio", 1)

    offset = 12
    data_size_offset = None
    while offset + 8 <= min(written, 1024 * 1024):
        sink.seek(offset)
        chunk = sink.read(8)
        if len(chunk) != 8:
            break
        chunk_size = int.from_bytes(chunk[4:8], "little")
        if chunk[:4] == b"data":
            data_size_offset = offset + 4
            actual_size = written - (offset + 8)
            if actual_size <= 0 or actual_size % 2:
                raise FileMemError("Video decoder emitted an invalid PCM data length.", "parser_video_audio", 1)
            if chunk_size not in (0xFFFFFFFF, actual_size):
                raise FileMemError("Video decoder emitted an inconsistent PCM data length.", "parser_video_audio", 1)
            break
        if chunk_size == 0xFFFFFFFF:
            raise FileMemError("Video decoder emitted an invalid WAV chunk.", "parser_video_audio", 1)
        offset += 8 + chunk_size + (chunk_size & 1)
    if data_size_offset is None:
        raise FileMemError("Video decoder WAV has no data chunk.", "parser_video_audio", 1)

    if riff_size == 0xFFFFFFFF:
        sink.seek(4)
        sink.write((written - 8).to_bytes(4, "little"))
    sink.seek(data_size_offset)
    sink.write((written - data_size_offset - 4).to_bytes(4, "little"))
    sink.seek(0)


def parse_keyframe_times(data, *, limit=MAX_KEYFRAME_POINTS):
    """Parse ffprobe timestamp rows into a bounded, deterministic list."""
    times = []
    seen = set()
    for raw in bytes(data or b"").decode("utf-8", errors="replace").splitlines():
        value = raw.strip().split(",", 1)[0]
        try:
            moment = float(value)
        except (TypeError, ValueError):
            continue
        if not 0 <= moment <= MAX_VIDEO_SECONDS:
            continue
        key = round(moment, 3)
        if key in seen:
            continue
        seen.add(key)
        times.append(key)
        if len(times) >= limit:
            break
    return times


def keyframe_times(probe, source_fd, check, *, limit=MAX_KEYFRAME_POINTS):
    """Return bounded keyframe presentation timestamps without decoding pixels."""
    deadline = time.monotonic() + DECODER_DEADLINE
    returncode, data = _capture(
        probe,
        source_fd,
        [
            "-select_streams", "v:0",
            "-skip_frame", "nokey",
            "-show_entries", "frame=best_effort_timestamp_time",
            "-of", "csv=p=0",
        ],
        check=check,
        deadline=deadline,
        limit=MAX_KEYFRAME_BYTES,
    )
    if returncode != 0:
        return []
    return parse_keyframe_times(data, limit=limit)


def probe_duration(probe, source_fd, check, *, format_only=False):
    """Read bounded container duration through ffprobe without decoding frames."""
    deadline = time.monotonic() + DURATION_PROBE_DEADLINE
    process = subprocess.Popen(
        [
            probe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            f"/proc/self/fd/{source_fd}",
            "-show_entries",
            "format=duration:stream=codec_type,duration",
            "-of",
            "json",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        pass_fds=(source_fd,),
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
    )
    output = bytearray()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FileMemError(
                        "Video duration probe exceeded its deadline.",
                        "parser_video_timeout",
                        1,
                    )
                if not selector.select(min(0.1, remaining)):
                    continue
                block = os.read(process.stdout.fileno(), 1024)
                if not block:
                    break
                output.extend(block)
                if len(output) > MAX_DURATION_BYTES:
                    raise FileMemError(
                        "Video duration probe output exceeded its limit.",
                        "parser_video_limit",
                        1,
                    )
        returncode = process.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired as exc:
        raise FileMemError(
            "Video duration probe exceeded its deadline.",
            "parser_video_timeout",
            1,
        ) from exc
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    if returncode != 0:
        return None
    return parse_duration_output(output, format_only=format_only)


def parse_duration_output(data, *, format_only=False):
    """Parse the bounded JSON projection emitted by ``probe_duration``."""
    try:
        payload = json.loads(data)
    except (TypeError, ValueError):
        return None
    durations = []
    if isinstance(payload, dict):
        fmt = payload.get("format")
        if isinstance(fmt, dict):
            durations.append(fmt.get("duration"))
        streams = payload.get("streams")
        if not format_only and isinstance(streams, list):
            durations.extend(
                row.get("duration")
                for row in streams
                if isinstance(row, dict) and row.get("codec_type") == "video"
            )
    values = []
    for value in durations:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(seconds) and 0 < seconds <= MAX_VIDEO_SECONDS:
            values.append(seconds)
    return max(values) if values else None


def audio_wav(decoder, source_fd, sink, check, *, max_seconds=AUDIO_DECODE_SECONDS):
    """Decode the first audio track to bounded mono PCM16 WAV written to sink.

    Returns the byte count written, or None when there is no usable audio track.
    """
    deadline = time.monotonic() + DECODER_DEADLINE
    returncode, written = _capture(
        decoder,
        source_fd,
        [
            "-vn",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-t",
            str(max_seconds),
            "-f",
            "wav",
            "-",
        ],
        check=check,
        deadline=deadline,
        limit=MAX_AUDIO_BYTES,
        sink=sink,
    )
    sink.flush()
    if returncode != 0 or written <= 44:
        return None
    _repair_streamed_wav_sizes(sink, written)
    return written
