"""Source files whose content defines the behaviour of an agent run.

Checkpoints and stored observations record this content, so a changed
implementation cannot silently reuse work produced by another one.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

_FILEMEM_ROOT = Path(__file__).resolve().parents[2]


def agent_source_files():
    """Return (package-relative name, path) pairs in a stable order."""
    paths = (_FILEMEM_ROOT / "agent").rglob("*.py")
    return sorted((path.relative_to(_FILEMEM_ROOT).as_posix(), path) for path in paths)


@lru_cache(maxsize=1)
def agent_source_digest():
    """Return one hash over the agent sources, read once per process."""
    digest = hashlib.sha256()
    for name, path in agent_source_files():
        digest.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
