"""Explicit opt-in model tools; independent of the fast parser contract."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


class ToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str = ""
    api_key_env: str = ""


@dataclass(frozen=True)
class ToolLimits:
    max_input_bytes: int = 2 * 1024**3
    max_units: int = 128
    max_frames: int = 128
    max_calls: int = 128
    max_audio_seconds: float = 7200
    max_selected_seconds: float = 600
    max_image_pixels: int = 4_000_000
    max_request_bytes: int = 32 * 1024**2
    max_response_bytes: int = 2 * 1024**2
    max_output_chars: int = 200_000
    timeout_seconds: float = 600
    request_timeout_seconds: float = 120
    # Page/segment admission and per-page layout retention are distinct limits.
    max_blocks: int = 128


@dataclass(frozen=True)
class ASRAdmission:
    """Application-owned admission of the next speech suffix after VAD, within the existing deadline."""
    max_chunks: int
    seconds_per_chunk: float
    remaining_seconds: float
    cost_basis: str


@dataclass
class ToolOptions:
    pages: list[int] | None = None
    frames: list[int] | None = None
    segments: list[tuple[float, float]] | None = None
    start: float = 0
    end: float | None = None
    fps: float | None = None
    max_image_resolution: int = 1280
    pdf_dpi: float = 144
    window_seconds: float = 10
    audio_chunk_seconds: float = 30
    query: str | None = None
    language: str = "auto"
    vad_threshold: float = 0.5
    vad_min_speech_seconds: float = 0.25
    vad_min_silence_seconds: float = 0.1
    mineru: Endpoint | None = None
    vision: Endpoint | None = None
    audio: Endpoint | None = None
    model_dir: Path | None = None
    limits: ToolLimits = field(default_factory=ToolLimits)

    def validate(self):
        for name in ("start", "pdf_dpi", "window_seconds", "audio_chunk_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name != "start" and value == 0):
                raise ValueError(f"invalid {name}")
        if self.end is not None and (not math.isfinite(self.end) or self.end <= self.start):
            raise ValueError("end must be finite and greater than start")
        if self.fps is not None and (not math.isfinite(self.fps) or self.fps <= 0):
            raise ValueError("fps must be finite and positive")
        if self.max_image_resolution < 16 or self.audio_chunk_seconds > 30:
            raise ValueError("resolution >=16 and audio_chunk_seconds <=30 required")
        if self.pages is not None and (not self.pages or any(type(x) is not int or x < 1 for x in self.pages)):
            raise ValueError("pages must be positive 1-based integers")
        if self.frames is not None and (not self.frames or any(type(x) is not int or x < 0 for x in self.frames)):
            raise ValueError("frames must be nonnegative 0-based integers")
        if self.frames is not None and self.fps is not None:
            raise ValueError("frames and fps are alternative video selectors")
        previous = -1.0
        if self.segments == []:
            raise ValueError("segments must not be empty")
        for start, end in self.segments or []:
            if not all(math.isfinite(v) for v in (start, end)) or start < 0 or end <= start or start < previous:
                raise ValueError("segments must be ordered, nonoverlapping finite intervals")
            previous = end
        for name, value in vars(self.limits).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid limit {name}")
        for name in ("max_units", "max_blocks", "max_frames", "max_calls", "max_image_pixels", "max_input_bytes", "max_request_bytes", "max_response_bytes", "max_output_chars"):
            if type(getattr(self.limits, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 0 < self.vad_threshold < 1 or self.vad_min_speech_seconds < 0 or self.vad_min_silence_seconds < 0:
            raise ValueError("invalid VAD settings")
