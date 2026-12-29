"""Bounded media selectors/rendering. Temporary decoded data is not cached."""
from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
import wave

from portable_file_parser.processes import run
from portable_file_parser.tools.contracts import ToolError


def intervals(duration, options, cap):
    if not math.isfinite(duration) or duration <= 0:
        raise ToolError("source duration is unknown or invalid")
    source = options.segments if options.segments is not None else [(options.start, options.end or duration)]
    result, used = [], 0.0
    truncated = False
    for start, end in source:
        end = min(end, duration)
        if start >= end:
            raise ToolError("selected interval is outside source duration")
        available = cap - used
        if available <= 0:
            truncated = True
            break
        actual_end = min(end, start + available)
        result.append((start, actual_end))
        used += actual_end - start
        if actual_end < end:
            truncated = True
    return result, truncated


def sparse_video_intervals(duration, cap, segment_seconds):
    """Spread a bounded automatic sparse pass over native timeline segments."""
    if duration <= cap or cap < segment_seconds:
        return [(0.0, min(duration, cap))], duration > cap
    slots = int(cap // segment_seconds)
    last = math.ceil(duration / segment_seconds) - 1
    indices = (
        [round(index * last / (slots - 1)) for index in range(slots)]
        if slots > 1 else [last // 2]
    )
    return [(index * segment_seconds, min((index + 1) * segment_seconds, duration))
            for index in indices], True


def chunks(ranges, seconds):
    for start, end in ranges:
        current = start
        while current < end - 1e-8:
            stop = min(current + seconds, end)
            yield current, stop
            current = stop


def sample_times(ranges, fps, limit, *, preserve_windows=False):
    requested = []
    for start, end in ranges:
        count = max(1, math.ceil((end - start) * fps - 1e-8))
        requested.extend(start + index / fps for index in range(count))
    if len(requested) <= limit:
        return requested, False
    if limit <= 0:
        return [], True

    # A bounded request over a long interval must still represent its full
    # temporal extent. Taking the first `limit` timestamps creates a prefix
    # bias (for example, a 12-frame query over a 150-second clip only sees the
    # opening 12 seconds). Distribute frame centers evenly across the selected
    # ranges while preserving gaps between disjoint ranges.
    total = sum(end - start for start, end in ranges)
    step = total / limit
    result = []
    for index in range(limit):
        position = (index + 0.5) * step
        for start, end in ranges:
            duration = end - start
            if position < duration:
                result.append(start + position)
                break
            position -= duration
    if preserve_windows and len(ranges) <= limit:
        groups = [[time for time in result if start <= time < end] for start, end in ranges]
        for (start, end), group in zip(ranges, groups):
            if not group:
                donor = max(groups, key=len)
                donor.pop()
                group.append(start + (end - start) / 2)
        result = [time for group in groups for time in group]
    return result, True


def run_ffmpeg(arguments, timeout, work):
    executable = shutil.which("ffmpeg")
    if not executable:
        raise ToolError("ffmpeg is required for audio/video tools")
    # Decode to a bounded requested output, not an unbounded captured stdout pipe.
    diagnostic = work / "ffmpeg.log"
    with diagnostic.open("wb") as error:
        try:
            result = run([executable, "-nostdin", "-y", "-v", "info", "-protocol_whitelist", "file,pipe", *arguments],
                         stdout=subprocess.DEVNULL, stderr=error, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ToolError("FFmpeg operation timed out") from exc
    with diagnostic.open("rb") as error:
        error.seek(max(0, diagnostic.stat().st_size - 65536))
        message = error.read(65536).decode(errors="replace")
    if result.returncode:
        raise ToolError("FFmpeg failed: " + message[-500:])
    return message


def audio_clip(path, start, end, work, timeout):
    import numpy as np
    output = work / "clip.wav"
    run_ffmpeg(["-ss", str(start), "-i", str(path), "-t", str(end - start), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output)], timeout, work)
    if output.stat().st_size > math.ceil((end - start) * 16000) * 2 + 65536:
        raise ToolError("decoded audio exceeded planned byte budget")
    with wave.open(str(output), "rb") as audio:
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if not len(samples):
        raise ToolError("selected audio clip is empty")
    return samples, output.read_bytes()


def _image_size(width, height, options, *, area_budget=False):
    """Downscale within both bounds; rectangular video may use its pixel area."""
    pixels = options.limits.max_image_pixels
    edge = min(options.max_image_resolution, pixels)
    if area_budget:
        factor = min(1., edge / width, edge / height, math.sqrt(pixels / width / height))
        return max(1, math.floor(width * factor)), max(1, math.floor(height * factor))
    cap = min(edge, max(1, math.floor(math.sqrt(pixels))))
    # Keep the existing image/PDF Pillow thumbnail rounding contract.
    return cap, cap


def image_bytes(image, options, *, area_budget=False):
    from PIL import Image
    size = _image_size(*image.size, options, area_budget=area_budget)
    if area_budget:
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
    else:
        image.thumbnail(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=88)
    data = buffer.getvalue()
    if len(data) > options.limits.max_request_bytes:
        raise ToolError("rendered image byte budget exceeded")
    return data, list(image.size)


def pdf_image(page, options):
    import fitz
    from PIL import Image
    # Compute render scale before allocation; huge PDF dimensions cannot allocate at full DPI.
    width, height = page.rect.width, page.rect.height
    if width <= 0 or height <= 0:
        raise ToolError("invalid PDF page dimensions")
    scale = min(options.pdf_dpi / 72, options.max_image_resolution / max(width, height),
                math.sqrt(options.limits.max_image_pixels / (width * height)))
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
    return image_bytes(Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples), options)


def video_image(path, work, options, timeout, timestamp=None, frame=None):
    from PIL import Image
    output = work / "frame.jpg"
    output.unlink(missing_ok=True)
    pixels = options.limits.max_image_pixels
    edge = min(options.max_image_resolution, pixels)
    factor = f"min(1\\,min({edge}/iw\\,min({edge}/ih\\,sqrt({pixels}/iw/ih))))"
    scale = f"scale=max(1\\,floor(iw*{factor})):max(1\\,floor(ih*{factor}))"
    if frame is not None:
        arguments = ["-i", str(path), "-map", "0:v:0", "-vf", f"select=eq(n\\,{frame}),showinfo,{scale}", "-vsync", "0"]
    else:
        # showinfo reports the decoded frame PTS relative to the seek point, so
        # requested + reported is the stream-relative PTS even across VFR gaps.
        arguments = ["-ss", str(timestamp), "-i", str(path), "-map", "0:v:0", "-vf", f"showinfo,{scale}"]
    message = run_ffmpeg([*arguments, "-frames:v", "1", "-an", str(output)], timeout, work)
    if not output.is_file():
        raise ToolError("video selector produced no frame")
    with Image.open(output) as image:
        data, size = image_bytes(image, options, area_budget=True)
    match = re.search(r"pts_time:(-?[0-9.]+(?:[eE][+-]?[0-9]+)?)", message)
    selection = {"frame": frame, "size_pixels": size, "resize_policy": "aspect-area-v2"}
    if frame is not None:
        selection.update(timestamp=float(match.group(1)) if match else None,
                         timestamp_method="decoded_frame_pts")
    elif match:
        selection.update(timestamp=timestamp + float(match.group(1)), requested_timestamp=timestamp,
                         timestamp_method="decoded_frame_pts")
    else:  # PTS unreadable: keep the request but never claim it is the decoded frame time
        selection.update(timestamp=timestamp, requested_timestamp=timestamp,
                         timestamp_method="requested_seek_seconds")
    return data, selection
