"""Bounds and fixed patterns shared by the application use cases."""

import re


MAX_CONCURRENT_RUNS = 8
MAX_RESIDENT_SESSIONS = 50
# Per-run ingestion bounds. These cap a single source reconciliation and are
# deliberately generous so ordinary trees are not truncated; subprocess
# RLIMITs and per-file byte caps remain the hard safety limits.
MAX_SOURCE_FILES = 20000
MAX_SOURCE_TEXT_BYTES = 512 * 1024 * 1024
INDEX_BATCH_FILES = 128
MAX_ASR_CALLS = 2000
MAX_SCOPED_PATHS = 1000
MAX_AGGREGATE_ROWS = 200000
MAX_EVIDENCE_SETS = 1000
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_VISION_CALLS = 200
MAP_NUMERIC = re.compile(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z])")
MAP_LABELED_NUMBER = re.compile(
    r"^\s*(?P<currency>[$€£])?\s*"
    r"(?P<number>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<percent>%)?\s*$"
)
EVENT_DATE_HEADER = re.compile(
    r"^\s*(?:date|event date|report date|timestamp|datetime|created at|recorded at)\s*[:=,]\s*(.+?)\s*$",
    re.IGNORECASE,
)
EVENT_TITLE_CONTEXT = re.compile(
    r"\b(?:report|event|meeting|visit|appointment|diary|journal|week|date|log|memo)\b",
    re.IGNORECASE,
)
CHAT_MESSAGE_LINE = re.compile(
    r"^\s*(?P<stamp>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)\s+[-–|]\s+(?P<actor>[^:]{1,100}):\s*(?P<text>\S.{0,1000})$"
)
MAX_DERIVED_EVENTS_PER_DOCUMENT = 5000
# Total, content-intrinsic event scan order: equal-instant rows must not page
# or hit the scan cap by insertion order (rowid); locus precedes the row id.
EVENT_SCAN_ORDER = ("t_start_ns IS NULL, t_start_ns, wall_start IS NULL, wall_start, "
                    "path, kind, locator IS NULL, locator, "
                    "summary IS NULL, summary, t_end_ns IS NULL, t_end_ns, id")
MAP_EMAIL = re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
MAP_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|"
    r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[,]?\s+\d{4})\b",
    re.IGNORECASE,
)
# Retained per-file sampled-frame observations (schema 12), newest first.
MAX_VIDEO_OBSERVATIONS = 512
MAX_VIDEO_MEMORY_SCAN_NODES = 512
MAX_IMAGE_OBSERVATIONS = 512
# A bounded prefix for the deterministic probe of a large video (no full copy).
VIDEO_PROBE_PREFIX = 8 * 1024 * 1024
# Bounded content sniffing: a header is read to detect a mislabeled or
# unrecognized type, and unknown-suffix ZIP files are peeked for OOXML parts.
OOXML_PEEK_BYTES = 2 * 1024 * 1024
# Containers whose magic bytes may override a mismatched or absent suffix.
DETECTABLE_SUFFIXES = frozenset(
    {".pdf", ".png", ".jpg", ".gif", ".webp", ".wav", ".mp3", ".mp4", ".mov", ".webm"}
)
# Extractor ids whose output is model-generated and must be indexed at layer 3.
MODEL_EXTRACTORS = frozenset({"builtin.silero_asr", "builtin.vision"})
VISUAL_PAGE_CLAIMS = frozenset({"NUMERIC-TABLE", "VISUAL-ATTR", "VISUAL-COMPARE"})
# Uniform R0 source digest policy: full raw-byte SHA-1 up to this bound.
CATALOG_DIGEST_MAX_BYTES = 4 * 1024 * 1024 * 1024
