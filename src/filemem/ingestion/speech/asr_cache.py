"""Pinned public model downloads; never receives audio or provider credentials."""

import hashlib
import os
from pathlib import Path
import stat
import tempfile
import time

import httpx

from filemem.errors import FileMemError

REVISION = "ff4177021cc41f7db950912b73ea4fdf7d01d8e7"
BASE_URL = f"https://huggingface.co/onnx-community/whisper-tiny/resolve/{REVISION}/"
FILES = {
    "tokenizer.json": (2480466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
    "config.json": (2243, "46aeea0a406afbeb563fc8e59ca10609203df4299af6a83f73752fef369efd2d"),
    "generation_config.json": (3772, "f5c67e5a4f7102f8cb4d058bc95da276bbc19eeec997267c3bb0f25ef68facd1"),
    "preprocessor_config.json": (339, "a6a76d28c93edb273669eb9e0b0636a2bddbb1272c3261e47b7ca6dfdbac1b8d"),
    "onnx/decoder_model_merged_uint8.onnx": (30719271, "8dca2dedbb3aaa64e840d60d9f58f12f5b6b259f62b6dcffe4b37a4d1edce808"),
}

# Exact previously shipped Windows-checkout bytes, accepted only in the cache.
# Downloads always require the canonical LF Git blobs above. Do not normalize
# arbitrary JSON/line endings or extend this to binary graphs.
CACHE_COMPATIBILITY = {
    "tokenizer.json": (2595318, "2eda9a75eb73d43029e4f99fb86729210e151481214e09899fd34e8ca83bbfa6"),
    "config.json": (2396, "34ada5da5964ed3076f97a7032fe459613094285574131db821f14d2504096d9"),
    "generation_config.json": (4021, "88e3e23d397033b0327d7efb3e0705d4e9e498d005dfe20e1fb95a921575e09a"),
    "preprocessor_config.json": (353, "86c752c0f26ae2cc92699a1805eb66366b01c9260b7d31c7bd142d6b9e56017a"),
}


class IntegrityError(ValueError):
    """Pinned model integrity failed; contains no provider response body."""


def _safe_path(path):
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError("symlink in model cache")


def _valid(path, size, digest, check, compatible=None):
    _safe_path(path)
    if not path.exists():
        return False
    info = path.stat()
    accepted = {(size, digest)}
    if compatible is not None:
        accepted.add(compatible)
    if not stat.S_ISREG(info.st_mode) or info.st_size not in {s for s, _ in accepted}:
        raise IntegrityError("invalid cached model size/type")
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(65536):
            check()
            hashed.update(block)
    if (info.st_size, hashed.hexdigest()) not in accepted:
        raise IntegrityError("invalid cached model checksum")
    return True


def _allowed(url):
    host = url.host
    return (url.scheme == "https" and not url.username and not url.password
            and url.port in (None, 443)
            and (host == "huggingface.co" or host.endswith(".huggingface.co")
                 or host.endswith(".hf.co") or host.endswith(".xethub.hf.co")))


def _download(client, name, target, size, digest, check):
    url = httpx.URL(BASE_URL + name)
    for _ in range(6):
        check()
        if not _allowed(url):
            raise ValueError("untrusted model redirect")
        with client.stream("GET", url) as response:
            if response.is_redirect:
                url = url.join(response.headers["location"])
                continue
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError("incomplete model response")
            if response.headers.get("content-encoding", "identity") != "identity":
                raise ValueError("compressed model response refused")
            hashed, received = hashlib.sha256(), 0
            with target.open("xb") as output:
                for block in response.iter_bytes(65536):
                    check()
                    received += len(block)
                    if received > size:
                        raise IntegrityError("model download size exceeded")
                    hashed.update(block)
                    output.write(block)
                if received != size or hashed.hexdigest() != digest:
                    raise IntegrityError("model download checksum mismatch")
                output.flush()
                os.fsync(output.fileno())
            return
    raise ValueError("too many model redirects")


def ensure_pack(root, check):
    """Fill missing default-cache assets under a cross-process lock on Linux.

    Existing corrupt assets fail closed, never silently replace owner data.
    Verified files publish atomically; interrupted installations can be retried.
    """
    import fcntl

    deadline = time.monotonic() + 180

    def checkpoint():
        check()
        if time.monotonic() >= deadline:
            raise FileMemError("Builtin ASR model download exceeded 180 seconds; retry indexing when ready.", "parser_model_timeout", 6)

    root = Path(root)
    try:
        checkpoint()
        _safe_path(root)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = root / ".download.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with os.fdopen(fd, "rb") as lock:
            if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
                raise ValueError("invalid model lock")
            while True:
                checkpoint()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.1)
            missing = [name for name, (size, digest) in FILES.items()
                       if not _valid(root / name, size, digest, checkpoint, CACHE_COMPATIBILITY.get(name))]
            if not missing:
                return
            # Public model assets only: use the operator's configured proxy
            # when direct egress is unavailable. HTTPS verification and the
            # pinned host/redirect, size and digest checks remain mandatory.
            with tempfile.TemporaryDirectory(prefix=".download-", dir=root) as staging:
                with httpx.Client(timeout=10, follow_redirects=False, trust_env=True,
                                  headers={"Accept-Encoding": "identity"}) as client:
                    for name in missing:
                        size, digest = FILES[name]
                        _download(client, name, Path(staging) / Path(name).name, size, digest, checkpoint)
                checkpoint()
                for name in missing:
                    target = root / name
                    _safe_path(target)
                    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    os.replace(Path(staging) / target.name, target)
    except FileMemError:
        raise
    except (OSError, ValueError, KeyError, httpx.HTTPError) as exc:
        code = ("parser_model_integrity" if isinstance(exc, IntegrityError) else
                "parser_model_network" if isinstance(exc, httpx.HTTPError) else
                "parser_model_cache")
        raise FileMemError("Builtin ASR cache/download failed: check network, free disk space and cache integrity. Reindex to retry, or set models.asr.local_model_path to a complete offline pack. No API fallback.", code, 6) from exc
