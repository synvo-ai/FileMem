"""Content-addressed immutable attachment objects; no parent metadata in the cache."""
import hashlib
import os
import tempfile
from pathlib import Path

DEFAULT_CACHE_DIR = Path("~/.cache/filemem/parser")


def resolve_cache_uri(uri: str, cache_dir=None) -> Path:
    scheme, _, digest = uri.partition("://sha256/")
    if scheme != "filemem-cache" or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid attachment cache URI")
    return Path(cache_dir or DEFAULT_CACHE_DIR).expanduser() / "objects" / "sha256" / digest[:2] / digest


def store_attachment(payload: bytes, cache_dir=None) -> dict:
    digest = hashlib.sha256(payload).hexdigest()
    uri = f"filemem-cache://sha256/{digest}"
    target = resolve_cache_uri(uri, cache_dir)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Verify an existing object rather than trusting an incomplete or modified cache entry.
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        descriptor, temporary = tempfile.mkstemp(prefix=".object-", dir=target.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    from portable_file_parser.utils import relative_path
    root = Path(cache_dir or DEFAULT_CACHE_DIR)
    reference = str(root / "objects" / "sha256" / digest[:2] / digest) if not root.is_absolute() else relative_path(target)
    return {"cache_uri": uri, "cache_path": reference, "sha256": digest}
