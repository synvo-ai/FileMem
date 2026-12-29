"""POSIX source access. No symlink traversal, special files, or hard links."""

import fnmatch
import hashlib
import json
import os
import stat
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path

from filemem.errors import FileMemError

MAX_FILE_BYTES = 2 * 1024 * 1024
# Marker for an unlocked prehash read failure; consumers fail closed on it.
PREHASH_FAILED = object()
MAX_PDF_BYTES = 256 * 1024 * 1024
DEFAULT_EXCLUDES = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "credentials*",
    "secrets*",
    ".git",
    ".ssh",
    ".aws",
    ".azure",
    ".venv",
    "__pycache__",
)


def absolute(path: str | Path) -> Path:
    # Do not resolve symlinks into an apparently safe path.
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


_PASS = threading.local()
_PASS_MAX_DIRECTORIES = 256


@contextmanager
def filesystem_pass():
    """Share pinned ancestor directories and symlink checks within one pass.

    One tool execution or validation pass on a large catalog otherwise opens
    every ancestor of every file (tens of thousands of ``open`` calls on a
    network filesystem). Inside a pass, a directory pinned by ``open_directory``
    keeps its descriptor (the inode stays pinned, components are still opened
    with ``O_NOFOLLOW``) and ``no_links`` remembers ancestor results. The pass is
    thread-local, nests by reusing the outer pass and ends with the call;
    nothing is retained across passes. File-level stats, access and policy
    checks are unchanged.
    """
    if getattr(_PASS, "state", None) is not None:
        yield
        return
    with ExitStack() as stack:
        _PASS.state = {"dirs": {}, "links": {}, "stack": stack}
        try:
            yield
        finally:
            _PASS.state = None


def no_links(path: Path) -> bool:
    state = getattr(_PASS, "state", None)
    try:
        if state is None:
            return all(not p.is_symlink() for p in (path, *path.parents))
        links = state["links"]
        if path.is_symlink():
            return False
        for parent in path.parents:
            cached = links.get(parent)
            if cached is None:
                cached = links[parent] = parent.is_symlink()
            if cached:
                return False
        return True
    except OSError:
        return False


def eligible(
    path: Path,
    root: Path,
    denies: list[Path],
    state: Path,
    excludes: list[str] | tuple[str, ...] = (),
) -> bool:
    return no_links(path) and _path_rules(path, root, denies, state, excludes)


def _path_rules(path, root, denies, state, excludes):
    """Lexical rules only; callers must independently enforce no-link access."""
    if not within(path, root) or within(path, state):
        return False
    if any(within(path, deny) for deny in denies):
        return False
    relative = path.relative_to(root) if path != root else Path(path.name)
    if any(
        fnmatch.fnmatchcase(part.lower(), pattern.lower())
        for part in relative.parts
        for pattern in DEFAULT_EXCLUDES
    ):
        return False
    return not any(
        fnmatch.fnmatchcase(relative.as_posix(), pattern) or relative.match(pattern)
        for pattern in excludes
    )


class AccessScan:
    """One locked validation pass. Never retain this object across output events."""

    def __init__(self, app):
        self.app = app
        self.denies = app._denies()
        self.sources = {}
        self.links = {}
        self.rules = {}

    def source(self, source_id):
        if source_id not in self.sources:
            source = self.app._source(source_id)
            self.sources[source_id] = (
                source,
                Path(source["root"]),
                json.loads(source["excludes"]),
                self.denies + self.app._source_denies(source_id),
            )
        return self.sources[source_id]

    def no_links(self, path):
        for part in (path, *path.parents):
            if part not in self.links:
                self.links[part] = not part.is_symlink()
            if not self.links[part]:
                return False
        return True

    def allowed(self, path, source_id, ancestors=False):
        source, root, excludes, denies = self.source(source_id)
        if not source["active"] or not within(path, root) or not self.no_links(path):
            return False
        paths = (path, *path.parents) if ancestors else (path,)
        for part in paths:
            if not within(part, root):
                continue
            key = (source_id, part)
            if key not in self.rules:
                self.rules[key] = _path_rules(
                    part, root, denies, self.app.root, excludes
                )
            if not self.rules[key]:
                return False
        return True


def read_bytes(path: Path) -> bytes:
    """Open each component relative to a pinned directory FD (Linux/WSL)."""
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        raise FileMemError(
            "Safe file access currently requires Linux/WSL.", "unsupported", 6
        )
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    fd = None
    try:
        for part in path.parts[1:-1]:
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            os.close(directory)
            directory = child
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise FileMemError("Only regular, non-hard-linked files are supported.")
        if before.st_size > MAX_FILE_BYTES:
            raise FileMemError("File exceeds the 2 MiB limit.")
        chunks = bytearray()
        while len(chunks) <= MAX_FILE_BYTES:
            block = os.read(fd, min(65536, MAX_FILE_BYTES + 1 - len(chunks)))
            if not block:
                break
            chunks.extend(block)
        after = os.fstat(fd)
        identity = lambda s: (
            s.st_dev,
            s.st_ino,
            s.st_size,
            s.st_mtime_ns,
            s.st_ctime_ns,
        )
        if len(chunks) > MAX_FILE_BYTES or identity(before) != identity(after):
            raise FileMemError("File changed during reading; retry indexing.")
        return bytes(chunks)
    finally:
        if fd is not None:
            os.close(fd)
        os.close(directory)


def hash_file(path: Path, *, destination=None, max_bytes=MAX_FILE_BYTES, check=None,
              algorithm="sha256"):
    """Hash/copy a safely opened source in 64 KiB blocks, never a full bytes object.

    The application supplies authorization and owns/cleans any private destination.
    Pin and recheck both the file descriptor and its live path before returning.
    """
    signature = lambda s: (
        s.st_dev,
        s.st_ino,
        s.st_mode,
        s.st_nlink,
        s.st_size,
        s.st_mtime_ns,
        s.st_ctime_ns,
    )
    with open_directory(path.parent) as directory:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise FileMemError("Only regular, non-hard-linked files are supported.")
            if before.st_size > max_bytes:
                raise FileMemError("File exceeds its input byte limit.")
            total, digest = 0, hashlib.new(algorithm)
            while True:
                if check:
                    check()
                block = os.read(fd, min(65536, max_bytes + 1 - total))
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise FileMemError("File exceeds its input byte limit.")
                digest.update(block)
                if destination is not None:
                    destination.write(block)
            with open_directory(path.parent) as live:
                after = os.stat(path.name, dir_fd=live, follow_symlinks=False)
            if (
                total != before.st_size
                or signature(before) != signature(os.fstat(fd))
                or signature(before) != signature(after)
            ):
                raise FileMemError("File changed during reading; retry indexing.")
            return digest.hexdigest()
        finally:
            os.close(fd)


def read_text(path: Path) -> str:
    text = read_bytes(path).decode("utf-8")
    if "\x00" in text:
        raise FileMemError("Binary content is unsupported.")
    return text


@contextmanager
def open_directory(path: Path):
    """Pin a directory without following any symlink component (Linux/WSL)."""
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        raise FileMemError("Safe directory access requires Linux/WSL.", "unsupported", 6)
    state = getattr(_PASS, "state", None)
    if state is not None:
        key = Path(path)
        pinned = state["dirs"].get(key)
        if pinned is None and len(state["dirs"]) < _PASS_MAX_DIRECTORIES:
            pinned = _open_directory_fd(key)
            state["stack"].callback(os.close, pinned)
            state["dirs"][key] = pinned
        if pinned is not None:
            yield pinned
            return
    fd = _open_directory_fd(Path(path))
    try:
        yield fd
    finally:
        os.close(fd)


def _open_directory_fd(path: Path) -> int:
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
            )
            os.close(fd)
            fd = child
    except BaseException:
        os.close(fd)
        raise
    return fd


# Streaming media identity: full hash for small files, bounded signature for large.
MEDIA_FULL_HASH_BYTES = 64 * 1024 * 1024
MEDIA_SIGNATURE_WINDOW = 1024 * 1024


@contextmanager
def open_source(path: Path):
    """Yield a validated read-only descriptor and stat for one regular file.

    The descriptor is ``O_NOFOLLOW`` and requires a regular, single-link file, so
    a caller can stream identity and hand the same handle to an external decoder
    without copying the file. Opening grants no authority by itself.
    """
    with open_directory(path.parent) as directory:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise FileMemError("Only regular, non-hard-linked files are supported.")
            yield fd, info
        finally:
            os.close(fd)


def media_signature_from_fd(
    fd,
    info,
    *,
    full_limit=MEDIA_FULL_HASH_BYTES,
    window=MEDIA_SIGNATURE_WINDOW,
    check=None,
):
    """Content version for a possibly large media file without copying it.

    Files at or below ``full_limit`` are SHA-256 hashed by streaming the descriptor
    in 64 KiB blocks (prefix ``sha256:``). Larger files use a bounded ``bounded:``
    signature over size, mtime and the first/last ``window`` bytes, which can miss a
    mid-file edit that preserves both size and mtime.
    """
    size = info.st_size
    if size <= full_limit:
        os.lseek(fd, 0, os.SEEK_SET)
        digest = hashlib.sha256()
        while True:
            if check:
                check()
            block = os.read(fd, 65536)
            if not block:
                break
            digest.update(block)
        return "sha256:" + digest.hexdigest()
    head = os.pread(fd, window, 0)
    tail = os.pread(fd, window, max(0, size - window))
    digest = hashlib.sha256()
    digest.update(str(size).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(info.st_mtime_ns).encode("ascii"))
    digest.update(b"\0")
    digest.update(head)
    digest.update(b"\0")
    digest.update(tail)
    return "bounded:" + digest.hexdigest()


def media_signature(path: Path, **kwargs):
    """Open ``path`` and return its bounded media identity signature."""
    with open_source(path) as (fd, info):
        return media_signature_from_fd(fd, info, **kwargs)
