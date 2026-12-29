"""Private immutable retained result collections; callers hold the application lock."""

import hashlib
import json
import os
import re
import stat
import uuid
from contextlib import contextmanager

from filemem.errors import FileMemError
from filemem.core.security import no_links

MAX_RESULT_BYTES = 1024 * 1024
MAX_RESULTS_BYTES = 4 * 1024 * 1024
MAX_DISK_BYTES = 256 * 1024 * 1024
MAX_FILES = 10000


def packed(value, maximum=MAX_RESULTS_BYTES):
    def check_strings(item):
        # Avoid first allocating an encoded copy of an arbitrarily large string.
        if isinstance(item, str) and len(item) > maximum:
            raise FileMemError("Full result exceeds storage capacity; narrow the request.",
                             "result_storage_full", 1)
        if isinstance(item, dict):
            for key, child in item.items():
                check_strings(key)
                check_strings(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check_strings(child)

    check_strings(value)
    data = bytearray()
    for chunk in json.JSONEncoder(ensure_ascii=False, sort_keys=True).iterencode(value):
        encoded = chunk.encode()
        if len(data) + len(encoded) > maximum:
            raise FileMemError("Full result storage quota exceeded; result not stored. Reopen existing refs or narrow the request.",
                             "result_storage_full", 1)
        data.extend(encoded)
    return bytes(data)


def validate_results(results):
    if not isinstance(results, dict) or len(results) > 100:
        raise FileMemError("Invalid result collection.", "result_unavailable", 1)
    for record in results.values():
        packed(record, MAX_RESULT_BYTES)
    return packed(results)


def descriptor(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def valid_descriptor(value):
    return (isinstance(value, dict) and set(value) == {"sha256", "bytes"}
            and isinstance(value["sha256"], str)
            and re.fullmatch(r"[a-f0-9]{64}", value["sha256"]) is not None
            and type(value["bytes"]) is int and 0 < value["bytes"] <= MAX_RESULTS_BYTES)


class ResultObjects:
    def __init__(self, root):
        self.root = root

    @contextmanager
    def directory(self, create=False):
        no_links(self.root)
        path = self.root / "result-objects"
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise OSError("Unsafe result directory")
            yield fd
        finally:
            os.close(fd)

    def _read(self, directory, ref):
        fd = os.open(ref["sha256"] + ".json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_size != ref["bytes"]
                    or info.st_nlink != 1 or info.st_uid != os.getuid() or info.st_mode & 0o077):
                raise ValueError("Unsafe result object")
            data = stream.read(MAX_RESULTS_BYTES + 1)
        if descriptor(data) != ref:
            raise ValueError("Invalid result digest")
        return data

    def get(self, ref):
        try:
            if not valid_descriptor(ref):
                raise ValueError()
            with self.directory() as directory:
                data = self._read(directory, ref)
            results = json.loads(data)
            try:
                validate_results(results)
            except FileMemError as exc:
                raise ValueError("Invalid result collection") from exc
            return results
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise FileMemError("Stored results are missing, corrupt or unsafe; read fresh evidence.",
                             "result_unavailable", 1) from exc

    def put(self, data):
        ref = descriptor(data)
        if not valid_descriptor(ref):
            raise FileMemError("Result object exceeds capacity.", "result_storage_full", 1)
        try:
            with self.directory(create=True) as directory:
                try:
                    self._read(directory, ref)
                    return ref
                except FileNotFoundError:
                    pass
                total, count = 0, 0
                with os.scandir(directory) as entries:
                    for entry in entries:
                        count += 1
                        total += entry.stat(follow_symlinks=False).st_size
                        if count >= MAX_FILES or total + len(data) > MAX_DISK_BYTES:
                            raise FileMemError("Retained result disk quota reached; expire/delete saved sessions before retrying.",
                                             "result_storage_full", 1)
                if len(data) > MAX_DISK_BYTES:
                    raise FileMemError("Retained result disk quota reached.", "result_storage_full", 1)
                temporary = uuid.uuid4().hex + ".tmp"
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.link(temporary, ref["sha256"] + ".json",
                            src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
                    os.fsync(directory)
                finally:
                    os.unlink(temporary, dir_fd=directory)
            return ref
        except (OSError, ValueError) as exc:
            raise FileMemError("Retained result publication failed; no session reference committed.",
                             "result_storage_full", 1) from exc

    def collect(self, db):
        """Only after commit. Corrupt reference metadata conservatively disables GC."""
        if db.in_transaction:
            return 0
        live = set()

        def visit(value):
            if isinstance(value, dict):
                if value.get("schema") == 2 and "results_object" not in value:
                    raise ValueError()
                if "results_object" in value:
                    ref = value["results_object"]
                    if not valid_descriptor(ref):
                        raise ValueError()
                    live.add(ref["sha256"] + ".json")
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        try:
            for table in ("retained_sessions", "recovery_decisions"):
                for row in db.execute(f"SELECT payload FROM {table}"):
                    if len(row[0].encode()) > 1024 * 1024:
                        return 0
                    data = json.loads(row[0])
                    if not isinstance(data, dict):
                        return 0
                    if table == "retained_sessions" and data.get("schema") not in (1, 2):
                        return 0
                    visit(data)
            removed = 0
            with self.directory() as directory, os.scandir(directory) as entries:
                for index, entry in enumerate(entries):
                    if index >= MAX_FILES:
                        break
                    if (entry.name not in live and
                            re.fullmatch(r"(?:[a-f0-9]{64}\.json|[a-f0-9]{32}\.tmp)", entry.name)
                            and entry.is_file(follow_symlinks=False)):
                        os.unlink(entry.name, dir_fd=directory)
                        removed += 1
            return removed
        except (OSError, ValueError, TypeError, RecursionError):
            return 0
