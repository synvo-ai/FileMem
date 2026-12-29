"""Small FileMem boundary for portable-tools media observations.

The portable package owns decoding/sampling/provider orchestration.  FileMem only
normalizes its JSON into a bounded observation payload; it must not reimplement
video sampling policy in the agent loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable
import hashlib
import io
import math
import re
import time
import wave

from filemem.errors import FileMemError
from filemem.runs.processing_usage import processing_attempt


VIDEO_TOOLS = {
    "sparse": "video.sparse",
    "dense": "video.dense",
    "query": "video.query",
}


class FileMemVisionProviders:
    """Portable-tools provider facade backed by FileMem's authorized VLM gateway."""

    def __init__(self, gateway, settings, authorize_send, check, usage=None,
                 usage_recorder=None, trace_recorder=None):
        self.gateway = gateway
        self.settings = settings
        self.authorize_send = authorize_send
        self.check = check
        self.usage = usage
        self.usage_recorder = usage_recorder
        self.trace_recorder = trace_recorder
        self.decode_workers = int(settings.get("ingestion.video.decode_workers", 2))
        self.media_batch_size = min(8, max(1, int(settings.get("models.vision.max_images_per_request", 1))))

    def local_stage(self, purpose, detail=None):
        record = getattr(self.usage_recorder, "local_stage", None)
        return record(purpose, detail) if callable(record) else nullcontext()

    def _record_trace(self, entry):
        if self.trace_recorder is None:
            return
        try:
            self.trace_recorder(entry)
        except Exception:
            # Diagnostics must never change provider or publication behavior.
            return

    @staticmethod
    def validate_video_caption(result, frames):
        """Validate attribution before the portable runner commits a video unit.

        This is a format check, not semantic approval or a refusal classifier.
        In particular, nonempty unlabelled refusal prose is not frame evidence.
        """
        from portable_file_parser.tools.frame_text import frame_text

        times = [frame.get('timestamp') for frame in frames]
        text = result.get('text') if isinstance(result, dict) else None
        if (not times or not isinstance(result, dict) or result.get('partial')
                or any(frame_text(text, times, t, require_markers=True) is None for t in times)):
            raise FileMemError(
                'Video caption must contain one nonempty FRAME entry per supplied timestamp, in order; '
                'an incomplete or unlabelled response was not stored as evidence.',
                'parser_video_caption_format', 1,
            )

    def chat(self, _kind, prompt, *, images=None, audio=None, timeout=None):
        if audio is not None:
            raise ValueError("FileMemVisionProviders does not handle audio")
        images = images or []
        if not images:
            raise ValueError("vision provider requires at least one image")
        try:
            max_images = int(self.settings.get("models.vision.max_images_per_request", 1))
        except (TypeError, ValueError):
            max_images = 1
        max_images = min(8, max(1, max_images))
        request_end = time.monotonic() + timeout if timeout is not None else None
        texts = []
        warnings = []
        successful_images = 0
        for offset in range(0, len(images), max_images):
            batch = images[offset:offset + max_images]
            self.check()
            request_settings = self.settings
            if request_end is not None:
                remaining = request_end - time.monotonic()
                if remaining <= 0:
                    raise FileMemError("Media request allowance exhausted.", "media_budget_exhausted", 1)
                request_settings = {**self.settings, "models.vision.timeout_sec": min(
                    self.settings.get("models.vision.timeout_sec", 300), remaining)}
            started_at = time.time()
            started = time.monotonic()
            succeeded = False
            text = None
            call_usage = {}
            batch_index = offset // max_images
            self._record_trace({
                "event": "vision_request_content",
                "batch": batch_index,
                "model": self.settings.get("models.answering.model"),
                "endpoint": self.settings.get("models.answering.base_url"),
                "prompt": prompt,
                "media_type": "image/jpeg",
                "images": [
                    {"sha256": hashlib.sha256(image).hexdigest(), "bytes": len(image)}
                    for image in batch
                ],
                "reasoning_mode": self.settings.get("models.answering.reasoning_mode", "default"),
                "reasoning_effort": self.settings.get("models.answering.reasoning_effort", "default"),
            })
            try:
                with processing_attempt(self.usage_recorder, call_usage, inputs=batch,
                                        prompt=prompt, settings=request_settings):
                    if len(batch) > 1:
                        describe_many = getattr(self.gateway, "describe_many", None)
                        if not callable(describe_many):
                            raise ValueError("vision gateway does not support opted-in multi-image requests")
                        text, _ = describe_many(
                            request_settings, batch, "image/jpeg", prompt,
                            self.authorize_send, self.check, call_usage,
                        )
                    else:
                        text, _ = self.gateway.describe(
                            request_settings, batch[0], "image/jpeg", prompt,
                            self.authorize_send, self.check, call_usage,
                        )
                succeeded = True
            except Exception as exc:
                code = exc.code if isinstance(exc, FileMemError) else type(exc).__name__
                self._record_trace({
                    "event": "vision_response_content",
                    "batch": batch_index,
                    "status": str(code)[:100],
                    "text": None,
                    "usage": call_usage,
                })
                if not texts:
                    raise
                warnings.append(
                    f"Vision batch {batch_index} failed ({str(code)[:80]}); later frames were not inspected."
                )
                break
            else:
                self._record_trace({
                    "event": "vision_response_content",
                    "batch": batch_index,
                    "status": "completed",
                    "text": text,
                    "usage": call_usage,
                })
                successful_images += len(batch)
            finally:
                if self.usage is not None:
                    self.usage.update(call_usage)
                if self.usage_recorder is not None:
                    self.usage_recorder(
                        operation="vision", started_at=started_at,
                        duration_ms=(time.monotonic() - started) * 1000,
                        request_bytes=sum(len(image) for image in batch), response_bytes=(len(text.encode("utf-8")) if isinstance(text, str) else None),
                        usage=call_usage, detail={"tool": "portable_vision", "kind": _kind,
                                                       "success": succeeded, "image_count": len(batch),
                                                       "finish_reason": call_usage.get("finish_reason")},
                    )
            texts.append(text)
        result = {"text": "\n\n".join(texts)}
        if warnings:
            result.update(
                partial=True,
                successful_images=successful_images,
                warnings=warnings,
            )
        return result


class FileMemAudioProviders:
    """Portable ASR bridge for local builtin or separately authorized API ASR."""

    def __init__(self, gateway, settings, authorize_send, check, usage=None,
                 local_asr=None, usage_recorder=None):
        self.gateway = gateway
        self.settings = settings
        self.authorize_send = authorize_send
        self.check = check
        self.usage = usage
        self.local_asr = local_asr
        self.usage_recorder = usage_recorder
        self._vad = None
        self.last_provenance = None
        self.decode_once = True
        self.asr_concurrency = (int(getattr(local_asr, "concurrency", 1))
                                if settings.get("models.asr.backend") == "builtin" else 1)

    def local_stage(self, purpose, detail=None):
        record = getattr(self.usage_recorder, "local_stage", None)
        return record(purpose, detail) if callable(record) else nullcontext()

    def vad(self, samples, check):
        """Run the pinned local VAD; ASR disclosure does not authorize remote VAD."""
        check()
        with self.local_stage("vad_setup"):
            if self._vad is None:
                from portable_file_parser.tools.local import SileroVAD
                self._vad = SileroVAD()
        from portable_file_parser.tools.contracts import ToolOptions
        with self.local_stage("vad", {"sample_count": len(samples)}):
            return {"segments": self._vad.detect(samples, ToolOptions(), check),
                    "provenance": self._vad.provenance}

    def vad_stream(self, options):
        """Keep Silero recurrent state across bounded decoder windows."""
        from portable_file_parser.tools.local import SileroVAD
        with self.local_stage("vad_setup"):
            if self._vad is None:
                self._vad = SileroVAD()
            session = self._vad.stream(options)
        provider = self
        class Session:
            def push(self, samples, check):
                with provider.local_stage("vad", {"sample_count": len(samples)}):
                    return session.push(samples, check)
            def finish(self):
                with provider.local_stage("vad_finalize"):
                    return session.finish()
        return Session()

    def transcribe(self, samples, check):
        check()
        stream = io.BytesIO()
        # portable_file_parser's decoder supplies normalized float32 PCM. WAV
        # here is explicitly signed 16-bit, so writing float bytes directly
        # corrupts every ASR chunk (and can trigger empty/token-limit results).
        if isinstance(samples, (bytes, bytearray, memoryview)):
            if len(samples) % 2:
                raise ValueError("int16 PCM bytes must have an even length")
            pcm = bytes(samples)
        else:
            import numpy as np
            audio = np.asarray(samples)
            if audio.dtype.kind == "f":
                if not np.isfinite(audio).all():
                    raise ValueError("audio samples must be finite")
                # DecodedAudio normalizes signed PCM16 by 32768. Its inverse
                # must preserve every integer sample, including -32768. Clip
                # before the cast so +1 cannot wrap; promote float16 first.
                scaled = np.rint(np.clip(audio, -1.0, 1.0).astype(np.float64) * 32768.0)
                pcm = np.clip(scaled, -32768, 32767).astype("<i2")
            elif audio.dtype.kind == "i" and audio.dtype.itemsize == 2:
                pcm = audio.astype("<i2", copy=False)
            else:
                raise ValueError("audio samples must be normalized floats or int16 PCM")
        if not isinstance(samples, (bytes, bytearray, memoryview)):
            pcm = pcm.tobytes()
        with wave.open(stream, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(pcm)
        self.check()
        wav = stream.getvalue()
        started_at = time.time()
        started = time.monotonic()
        succeeded = False
        text = None
        call_usage = {}
        try:
            request_settings = self.settings
            if self.settings.get("models.asr.backend") != "builtin":
                remaining = getattr(self, "request_seconds_remaining", lambda: 60)()
                request_settings = {**self.settings, "_media_request_timeout": max(.001, min(60, remaining))}
            with processing_attempt(self.usage_recorder, call_usage, inputs=[wav], settings=request_settings):
                if self.settings.get("models.asr.backend") == "builtin":
                    if self.local_asr is None:
                        raise ValueError("builtin ASR requires the supervised local worker")
                    if getattr(self.local_asr, "supports_usage", False):
                        text = self.local_asr.transcribe(wav, usage=call_usage)
                    else:
                        text = self.local_asr.transcribe(wav)
                else:
                    text = self.gateway.transcribe(
                        request_settings,
                        wav, self.authorize_send, self.check, call_usage,
                    )
                    call_usage["inference_performed"] = True
            succeeded = True
            if isinstance(text, dict) and isinstance(text.get("provenance"), dict):
                self.last_provenance = dict(text["provenance"])
            return text if isinstance(text, dict) else {"text": text}
        finally:
            if self.usage is not None:
                self.usage.update(call_usage)
            if self.usage_recorder is not None:
                self.usage_recorder(
                    operation="asr", started_at=started_at,
                    duration_ms=(time.monotonic() - started) * 1000,
                    request_bytes=len(wav),
                    response_bytes=(len(text.encode("utf-8")) if isinstance(text, str) else None),
                    usage=call_usage,
                    detail={"tool": "portable_audio", "local": self.settings.get("models.asr.backend") == "builtin",
                            "success": succeeded},
                )


class FileMemDocumentProviders:
    """Portable PDF provider backed by FileMem's document MinerU gateway."""

    def __init__(self, gateway, settings, authorize_send, check, usage=None,
                 usage_recorder=None):
        self.gateway = gateway
        self.settings = {**settings, "models.vision.backend": "mineru"}
        self.authorize_send = authorize_send
        self.check = check
        self.usage = usage
        self.usage_recorder = usage_recorder

    def mineru(self, image, *, timeout=None):
        self.check()
        started_at = time.time()
        started = time.monotonic()
        succeeded = False
        text = None
        blocks = None
        call_usage = {}
        try:
            settings = self.settings
            if timeout is not None:
                settings = {**settings, "models.vision.timeout_sec": min(
                    settings.get("models.vision.timeout_sec", 300), timeout)}
            prompt = "Parse document structure, tables and layout."
            with processing_attempt(self.usage_recorder, call_usage, inputs=[image], prompt=prompt, settings=settings):
                text, blocks = self.gateway.describe(
                    settings, image, "image/png", prompt,
                    self.authorize_send, self.check, call_usage,
                )
            succeeded = True
        finally:
            if self.usage is not None:
                self.usage.update(call_usage)
            if self.usage_recorder is not None:
                self.usage_recorder(
                    operation="vision", started_at=started_at,
                    duration_ms=(time.monotonic() - started) * 1000,
                    request_bytes=len(image),
                    response_bytes=(len(text.encode("utf-8")) if isinstance(text, str) else None),
                    usage=call_usage,
                    detail={"tool": "portable_document", "backend": "mineru", "success": succeeded},
                )
        # VisionGateway normalizes MinerU output as located ``text`` segments;
        # portable_file_parser's runner consumes provider blocks as
        # ``content``/``type``. Preserve the text when bridging those contracts
        # or the runner reports successful, empty PDF pages and nothing can be
        # indexed or cited.
        normalized = []
        for block in blocks or ():
            if not isinstance(block, dict):
                continue
            content = block.get("text")
            if not isinstance(content, str) or not content.strip():
                continue
            item = {
                "content": content.strip(),
                "type": block.get("block_type"),
            }
            if block.get("bbox") is not None:
                item["bbox"] = block["bbox"]
            normalized.append(item)
        return {"text": text, "blocks": normalized}


@dataclass(frozen=True)
class PortableMediaObservation:
    mode: str
    status: str
    units: tuple[dict[str, Any], ...]
    coverage: dict[str, Any]
    warnings: tuple[str, ...]
    query: str | None = None


def _document_unit(unit: dict[str, Any]) -> dict[str, Any]:
    """Retain bounded PDF identity/layout fields across the shared adapter."""
    page = unit.get("page")
    if page is None and unit.get("locator") == "operation" and unit.get("status") == "error":
        return {}
    if type(page) is not int or page < 1 or unit["locator"] != f"page:{page}":
        raise ValueError("portable document unit has invalid page identity")
    if "text" in unit and not isinstance(unit["text"], str):
        raise ValueError("portable document text must be a string")
    extra = {"page": page}
    if "blocks" not in unit:
        return extra
    blocks = unit["blocks"]
    if not isinstance(blocks, list) or len(blocks) > 512:
        raise ValueError("portable document blocks exceed the boundary")
    clean = []
    chars = 0
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("portable document block must be an object")
        content, kind, angle = (block.get(key) for key in ("content", "type", "angle"))
        if content is not None and not isinstance(content, str):
            raise ValueError("portable document block content must be text or null")
        if kind is not None and (not isinstance(kind, str) or len(kind) > 80):
            raise ValueError("portable document block type is invalid")
        if angle is not None and (type(angle) not in (int, float) or not math.isfinite(angle)):
            raise ValueError("portable document block angle is invalid")
        chars += len(content or "")
        if chars > 200_000:
            raise ValueError("portable document block content exceeds the boundary")
        value = {"type": kind, "content": content, "angle": angle}
        if "bbox" in block:
            box = block["bbox"]
            if (not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(x) not in (int, float) or not math.isfinite(x)
                           or not 0 <= x <= 1 for x in box)
                    or box[0] > box[2] or box[1] > box[3]):
                raise ValueError("portable document block bbox is invalid")
            value["bbox"] = list(box)
        clean.append(value)
    extra["blocks"] = clean
    return extra


def adapt_video_result(result: dict[str, Any], *, mode: str) -> PortableMediaObservation:
    """Validate the portable-tools envelope without interpreting model prose."""
    if mode not in VIDEO_TOOLS and mode not in {"audio", "document"}:
        raise ValueError("mode must be sparse, dense, query, audio or document")
    if not isinstance(result, dict):
        raise ValueError("portable video result must be an object")
    status = result.get("status")
    if status not in {"ok", "partial", "error"}:
        raise ValueError("portable video result has invalid status")
    units = result.get("units", [])
    if not isinstance(units, list) or len(units) > 512:
        raise ValueError("portable video units exceed the boundary")
    clean = []
    for unit in units:
        if not isinstance(unit, dict) or not isinstance(unit.get("locator"), str):
            raise ValueError("portable video unit has no locator")
        value = {
            key: unit[key] for key in
            ("locator", "start", "end", "frames", "text", "status", "error")
            if key in unit
        }
        if mode == "document":
            value.update(_document_unit(unit))
        clean.append(value)
    coverage = result.get("coverage", {})
    if not isinstance(coverage, dict):
        raise ValueError("portable video coverage must be an object")
    warnings = result.get("warnings", [])
    if not isinstance(warnings, list) or any(not isinstance(item, str) for item in warnings):
        raise ValueError("portable video warnings must be strings")
    query = result.get("query")
    if query is not None and not isinstance(query, str):
        raise ValueError("portable video query must be a string")
    return PortableMediaObservation(mode, status, tuple(clean), dict(coverage), tuple(warnings), query)


def run_video(path: Path, mode: str, *, query: str | None = None,
              options: Any = None, providers: Any = None,
              runner: Callable[..., dict[str, Any]] | None = None) -> PortableMediaObservation:
    """Run one portable video mode through an injectable runner boundary."""
    if mode not in VIDEO_TOOLS:
        raise ValueError("video mode must be sparse, dense or query")
    if mode == "query" and (not isinstance(query, str) or not query.strip()):
        raise ValueError("query mode requires a non-empty query")
    if runner is None:
        from portable_file_parser.tools import run_tool
        runner = run_tool
    if options is None:
        from portable_file_parser.tools import ToolOptions
        options = ToolOptions(query=query)
    elif query is not None:
        options.query = query
    result = runner(str(path), VIDEO_TOOLS[mode], options, providers=providers)
    return adapt_video_result(result, mode=mode)


def run_audio_transcription(path: Path, *, options: Any = None,
                            providers: Any = None,
                            runner: Callable[..., dict[str, Any]] | None = None) -> PortableMediaObservation:
    """Run full-stream portable audio transcription through an injected runner."""
    if runner is None:
        from portable_file_parser.tools import run_tool
        runner = run_tool
    if options is None:
        from portable_file_parser.tools import ToolOptions
        options = ToolOptions()
    result = runner(str(path), "audio.transcribe", options, providers=providers)
    return adapt_video_result(result, mode="audio")


def run_audio_vad(path: Path, *, options: Any = None,
                  providers: Any = None,
                  runner: Callable[..., dict[str, Any]] | None = None) -> PortableMediaObservation:
    """Run full-stream local VAD without dispatching any ASR request."""
    if runner is None:
        from portable_file_parser.tools import run_tool
        runner = run_tool
    if options is None:
        from portable_file_parser.tools import ToolOptions
        options = ToolOptions()
    result = runner(str(path), "audio.vad", options, providers=providers)
    return adapt_video_result(result, mode="audio")


def run_pdf_parse(path: Path, *, options: Any = None, providers: Any = None,
                  runner: Callable[..., dict[str, Any]] | None = None) -> PortableMediaObservation:
    """Run full-file PDF layout parsing through the portable tool boundary."""
    if runner is None:
        from portable_file_parser.tools import run_tool
        runner = run_tool
    if options is None:
        from portable_file_parser.tools import ToolOptions
        options = ToolOptions()
    result = runner(str(path), "pdf.parse", options, providers=providers)
    return adapt_video_result(result, mode="document")


def observation_result(observation: PortableMediaObservation, *, source_id: str,
                       path: str, version: str) -> dict[str, Any]:
    """Convert normalized portable units to AgentRun's citable frame shape."""
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source_id is required")
    frames = []
    for unit in observation.units:
        if unit.get("status") != "ok" or not unit.get("text"):
            continue
        locator = str(unit["locator"])
        frame = {"locator": locator, "observation": str(unit["text"])}
        if "start" in unit:
            frame["start"] = unit["start"]
        if "end" in unit:
            frame["end"] = unit["end"]
        frame["unit_id"] = "obs:" + hashlib.sha256(
            f"{source_id}\0{path}\0{version}\0{locator}".encode()
        ).hexdigest()
        frames.append(frame)
    if not frames:
        error = next((unit.get("error") for unit in observation.units
                      if isinstance(unit.get("error"), dict)), None)
        if error is not None:
            # Known provider codes are restored by AgentRun before adaptation.
            # Retain the first remaining failure rather than replacing a path,
            # probe or decoder error with an unexplained empty-frame message.
            kind = str(error.get("type") or "processing error")[:80]
            message = str(error.get("message") or "No usable observation")[:1000]
            raise FileMemError(
                f"Video processing failed ({kind}): {message}",
                "parser_video_decoder", 1,
            )
    return {
        "mode": observation.mode,
        "status": observation.status,
        "query": observation.query,
        "coverage": observation.coverage,
        "warnings": list(observation.warnings),
        "frames": frames,
    }


def transcript_result(observation: PortableMediaObservation) -> dict[str, Any]:
    """Convert portable audio/document units into located observations."""
    segments = []
    warnings = list(observation.warnings)
    for unit in observation.units:
        if unit.get("status") != "ok" or not unit.get("text"):
            error = unit.get("error")
            if isinstance(error, dict):
                kind = str(error.get("type", "Error"))[:80]
                message = re.sub(
                    r"(?:[A-Za-z]:)?[/\\][^\s:'\"]+",
                    lambda match: Path(match.group(0)).name or "[root]",
                    str(error.get("message", "")),
                )[:240]
                warnings.append(
                    f"Audio segment {str(unit.get('locator', 'unknown'))[:80]} "
                    f"failed ({kind}): {message or 'no diagnostic available'}"
                )
            continue
        item = {"locator": str(unit["locator"]),
                "observation": str(unit["text"])}
        if "start" in unit:
            item["start"] = unit["start"]
        if "end" in unit:
            item["end"] = unit["end"]
        for key in ("page", "blocks"):
            if key in unit:
                item[key] = unit[key]
        segments.append(item)
    result = {"mode": observation.mode, "status": observation.status,
              "query": observation.query, "coverage": observation.coverage,
              "warnings": warnings[:32], "observations": segments}
    if observation.status != "ok" or observation.coverage.get("failed_units", 0):
        result["next_action"] = (
            "Reuse indexed successful transcript units. Within the shared media budget, "
            "a later call can build unattempted gaps; completed units are not retranscribed. "
            "Failed or interrupted external operations are not replayed. State the remaining "
            "speech-coverage limitation when no unattempted work fits."
        )
    return result
