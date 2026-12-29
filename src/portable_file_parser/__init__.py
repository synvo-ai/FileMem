"""Portable bounded file parsing."""

from portable_file_parser.core import ParseOptions, parse_file
from portable_file_parser.location import DEFAULT_LOCATION_METADATA_FILES
from portable_file_parser.models import Limits
from portable_file_parser.attachments.cache import DEFAULT_CACHE_DIR, resolve_cache_uri

__all__ = ["DEFAULT_CACHE_DIR", "DEFAULT_LOCATION_METADATA_FILES", "Limits", "ParseOptions", "parse_file", "resolve_cache_uri"]
__version__ = "0.13.0"
