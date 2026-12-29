"""Trusted processing descriptors, independent of model-visible tool registration."""

from dataclasses import dataclass
from typing import BinaryIO, Protocol

MAX_VIDEO_BYTES = 64 * 1024 * 1024
MAX_NOTEBOOK_BYTES = 16 * 1024 * 1024
MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024
MAX_OFFICE_BYTES = 32 * 1024 * 1024
MAX_PPTX_BYTES = 64 * 1024 * 1024
MAX_SQLITE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class Capability:
    kind: str
    version: str
    media_type: str
    max_input_bytes: int = 2 * 1024 * 1024
    execution: str = "isolated_local"
    agent_tool: bool = False


CAPABILITIES = {
    "pdf": Capability("pdf", "4", "application/pdf", 256 * 1024 * 1024),
    "docx": Capability("docx", "2", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", MAX_OFFICE_BYTES),
    "eml": Capability("eml", "3", "message/rfc822", 16 * 1024 * 1024),
    "pptx": Capability(
        "pptx",
        "3",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        MAX_PPTX_BYTES,
    ),
    "xlsx": Capability("xlsx", "2", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", MAX_OFFICE_BYTES),
    # SQLite is opened read-only by the portable parser; no extensions or
    # caller-supplied SQL are executed.
    "sqlite": Capability("sqlite", "1", "application/vnd.sqlite3", MAX_SQLITE_BYTES),
    "ics": Capability("ics", "5", "text/calendar"),
    "ipynb": Capability("ipynb", "1", "application/x-ipynb+json", MAX_NOTEBOOK_BYTES),
    "pt": Capability("pt", "1", "application/octet-stream", MAX_CHECKPOINT_BYTES),
    "pth": Capability("pth", "1", "application/octet-stream", MAX_CHECKPOINT_BYTES),
    "mp4": Capability("mp4", "1", "video/mp4", MAX_VIDEO_BYTES),
    "m4v": Capability("m4v", "1", "video/x-m4v", MAX_VIDEO_BYTES),
    "mov": Capability("mov", "1", "video/quicktime", MAX_VIDEO_BYTES),
    "webm": Capability("webm", "1", "video/webm", MAX_VIDEO_BYTES),
    "mkv": Capability("mkv", "1", "video/x-matroska", MAX_VIDEO_BYTES),
}


class Processor(Protocol):
    """An implementation receives approved input, never authority to open sources."""

    def process(self, capability: Capability, source: BinaryIO) -> dict: ...


class IsolatedLocalProcessor:
    def process(self, capability: Capability, source: BinaryIO) -> dict:
        from filemem.ingestion.rich import parse_file

        # Only built-in descriptors, never a caller-selected import/command/URL.
        if CAPABILITIES.get(capability.kind) != capability:
            raise ValueError("Unregistered processing capability")
        return parse_file(source, capability.kind)
