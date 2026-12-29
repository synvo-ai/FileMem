"""Bounded parser launcher; private snapshots in, structured data out, no source paths."""

import base64
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time

from filemem.errors import FileMemError
from filemem.ingestion.capabilities import CAPABILITIES

AUDIO_PROBE_MAX_BYTES = 128 * 1024 * 1024
IMAGE_CATALOG_MAX_BYTES = 32 * 1024 * 1024


def parse(data, kind):
    """Compatibility entry for bounded byte fixtures and DOCX."""
    limit = CAPABILITIES[kind].max_input_bytes if kind in CAPABILITIES else 2 * 1024 * 1024
    if len(data) > limit:
        raise FileMemError("Parser input exceeds its byte limit.")
    with tempfile.TemporaryFile() as input_file:
        input_file.write(data)
        input_file.flush()
        input_file.seek(0)
        return parse_file(input_file, kind)


def render_pdf_page(input_file, page, *, _deadline=None):
    """Render one PDF page in the isolated worker; returns media type and bytes."""
    if type(page) is not int or not 1 <= page <= 1000:
        raise FileMemError("PDF page must be 1–1000.", "invalid_tool", 2)
    result = parse_file(input_file, "pdf", ("pdf_page", str(page)),
                        **({"_deadline": _deadline} if _deadline is not None else {}))
    try:
        data = base64.b64decode(result["data"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise FileMemError("Parser returned invalid output.", "parser_error", 1) from exc
    return result["media_type"], data, result["pages"]


def parse_file(input_file, kind, worker_args=None, *, _deadline=None):
    if sys.platform != "linux" or kind not in {*CAPABILITIES, "probe", "audio_probe", "image_catalog"}:
        raise FileMemError(
            "Rich parsing requires Linux and libseccomp.", "unsupported", 6
        )
    limit = (
        CAPABILITIES[kind].max_input_bytes
        if kind in CAPABILITIES
        else AUDIO_PROBE_MAX_BYTES if kind == "audio_probe"
        else IMAGE_CATALOG_MAX_BYTES if kind == "image_catalog"
        else 2 * 1024 * 1024
    )
    if os.fstat(input_file.fileno()).st_size > limit:
        raise FileMemError("Parser input exceeds its byte limit.")
    deadline = min(time.monotonic() + 60, _deadline if _deadline is not None else float("inf"))
    if deadline <= time.monotonic():
        raise FileMemError("Parser parent time budget exhausted.", "parser_timeout", 1)
    worker = Path(__file__).with_name("sandbox") / "worker.py"
    # Caller owns this anonymous snapshot; worker receives no original path.
    input_file.seek(0)
    with subprocess.Popen(
        [sys.executable, "-I", "-B", str(worker), *(worker_args or (kind,))],
        stdin=input_file,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
    ) as process:
        chunks = bytearray()
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise FileMemError(
                            "Parser time allowance exhausted (maximum 60 seconds).", "parser_timeout", 1
                        )
                    block = os.read(process.stdout.fileno(), 65536)
                    if not block:
                        break
                    chunks.extend(block)
                    if len(chunks) > 4 * 1024 * 1024:
                        raise FileMemError(
                            "Parser output exceeded 4 MiB.", "parser_error", 1
                        )
            if process.wait(timeout=max(0.001, deadline - time.monotonic())):
                raise FileMemError(
                    "Parser dependency, isolation or document validation failed.",
                    "parser_error", 1,
                )
            result = json.loads(chunks)
            if (
                isinstance(result, dict)
                and result.get("error") == "page_range"
                and type(result.get("pages")) is int
            ):
                raise FileMemError(
                    f"Page is out of range; this PDF has {result['pages']} pages.",
                    "invalid_tool",
                    2,
                )
            if not isinstance(result, dict) or "error" in result:
                raise ValueError()
            return result
        except (ValueError, subprocess.TimeoutExpired) as exc:
            raise FileMemError("Parser returned invalid output.", "parser_error", 1) from exc
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def probe_document_inventory_snapshot(input_file, kind):
    """Measure native structural units without parsing bodies or rendering pages."""
    if kind not in {"pdf", "pptx", "xlsx"}:
        raise FileMemError("Unsupported native inventory.", "unsupported", 6)
    result = parse_file(input_file, kind, ("catalog_counts", kind))
    if (set(result) != {"kind", "count"} or result["kind"] != kind
            or type(result["count"]) is not int or result["count"] < 0):
        raise FileMemError("Invalid native inventory result.", "parser_error", 1)
    return {"status": "measured", "kind": kind, "count": result["count"],
            "producer": "builtin.catalog_inventory", "version": "1",
            "method": "native_container_inventory"}


def probe_audio_duration_snapshot(data, suffix):
    """Read WAV/MP3/MP4/M4A duration in the seccomp worker, without bwrap."""
    import math

    if suffix not in {".wav", ".mp3", ".mp4", ".m4a"}:
        raise FileMemError("Unsupported audio container.", "unsupported", 6)
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise FileMemError("Audio duration probe requires a non-empty snapshot.", "parser_error", 1)
    if len(data) > AUDIO_PROBE_MAX_BYTES:
        raise FileMemError("Audio duration probe exceeds its byte limit.", "parser_error", 1)
    with tempfile.TemporaryFile() as snapshot:
        snapshot.write(data)
        snapshot.flush()
        snapshot.seek(0)
        result = parse_file(snapshot, "audio_probe", ("audio_probe", suffix))
    duration = result.get("duration_seconds") if isinstance(result, dict) else None
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise FileMemError("Audio duration parser returned invalid output.", "parser_error", 1)
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise FileMemError("Audio duration parser returned invalid output.", "parser_error", 1)
    return {
        "producer": "builtin.audio_container",
        "version": "1",
        "duration_seconds": duration,
        "status": "measured",
    }


def probe_image_catalog_snapshot(input_file):
    """Perceptual hash and explicit EXIF GPS of one image snapshot, seccomp worker."""
    import math
    import re

    result = parse_file(input_file, "image_catalog")
    if (not isinstance(result, dict)
            or set(result) != {"format", "width", "height", "phash", "algorithm", "gps", "original_time"}
            or result["format"] not in {"png", "jpeg", "gif", "webp"}
            or not isinstance(result["phash"], str)
            or not re.fullmatch(r"[0-9a-f]{16}", result["phash"])
            or result["algorithm"] != "dhash64-exif-oriented-first-frame:v1"
            or any(type(result[key]) is not int or result[key] <= 0 for key in ("width", "height"))):
        raise FileMemError("Invalid image catalog result.", "parser_error", 1)
    gps = result["gps"]
    if gps is not None:
        if (not isinstance(gps, dict) or set(gps) != {"latitude", "longitude"}
                or any(type(gps[key]) not in {int, float} or not math.isfinite(gps[key])
                       for key in gps)
                or not -90 <= gps["latitude"] <= 90 or not -180 <= gps["longitude"] <= 180):
            raise FileMemError("Invalid image catalog result.", "parser_error", 1)
    original = result["original_time"]
    if original is not None:
        from datetime import datetime
        try:
            if (not isinstance(original, dict) or set(original) != {"local", "offset"}
                    or not isinstance(original["local"], str)
                    or datetime.fromisoformat(original["local"]).tzinfo is not None
                    or (original["offset"] is not None
                        and not re.fullmatch(r"[+-]\d{2}:\d{2}", str(original["offset"])))):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise FileMemError("Invalid image catalog result.", "parser_error", 1) from exc
    return {**result, "status": "measured", "producer": "builtin.image_catalog", "version": "2"}
