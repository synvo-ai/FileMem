from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Limits:
    max_file_bytes: int = 256 * 1024 * 1024
    max_magic_bytes: int = 4096
    max_text_chars: int = 2_000_000
    max_rows: int = 10_000
    max_cells: int = 100_000
    max_pages: int = 1_000
    max_table_pages: int = 3
    max_archive_members: int = 10_000
    max_archive_uncompressed_bytes: int = 512 * 1024 * 1024
    max_archive_compression_ratio: int = 200
    archive_ratio_floor_bytes: int = 8 * 1024 * 1024
    max_attachment_bytes: int = 32 * 1024 * 1024
    max_attachment_depth: int = 4
    max_attachments: int = 100
    max_total_attachment_bytes: int = 64 * 1024 * 1024
    max_pickle_scan_bytes: int = 4 * 1024 * 1024
    max_full_hash_bytes: int = 32 * 1024 * 1024
    fingerprint_sample_bytes: int = 1024 * 1024
    max_numpy_header_bytes: int = 64 * 1024
    max_array_value_bytes: int = 8 * 1024 * 1024
    max_array_sample_bytes: int = 64 * 1024
    max_image_pixels: int = 40_000_000
    # Indexed text view, kept at the max_text_chars bound so that long
    # reports are not cut before their later sections.
    max_llm_chars: int = 2_000_000
    max_llm_section_chars: int = 20_000
    max_llm_sections: int = 1_000


@dataclass
class ParseResult:
    name: str
    path: str
    type: str
    modality: str
    size: int
    creation_date: str | None
    modification_date: str | None
    latitude: float | None = None
    longtitude: float | None = None
    location: str | None = None
    content: str | list[dict[str, Any]] | dict[str, Any] = ""
    schema_version: str = "portable-file-parser/5"
    detected_type: str | None = None
    mime_type: str | None = None
    parser: str = "metadata"
    parser_version: str = "13"
    detection: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    attachments: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
