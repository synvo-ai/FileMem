"""Volatile bounded decode/probe reuse, never authorization or evidence memory."""
import copy
import json
import threading
from collections import OrderedDict

from filemem.errors import FileMemError


class RunMediaCache:
    def __init__(self, max_bytes=16 * 1024**2, max_entries=64):
        self.lock = threading.Lock()
        self.entries = OrderedDict()
        self.bytes = 0
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.hits = 0

    def obtain(self, key, version, check, compute):
        # The caller owns live access/source checks; never cache their verdict.
        check()
        before = version()
        identity = (key, before)
        with self.lock:
            cached = self.entries.get(identity)
            if cached is not None:
                self.entries.move_to_end(identity)
                self.hits += 1
        value = copy.deepcopy(cached[0]) if cached is not None else compute()
        check()
        if version() != before:
            raise FileMemError("Media changed during decode/probe; cached output discarded.",
                             "source_changed", 1)
        if cached is None:
            size = self._size(value)
            if size <= self.max_bytes:
                with self.lock:
                    old = self.entries.pop(identity, None)
                    if old is not None:
                        self.bytes -= old[1]
                    self.entries[identity] = (copy.deepcopy(value), size)
                    self.bytes += size
                    while self.bytes > self.max_bytes or len(self.entries) > self.max_entries:
                        _, (_, removed) = self.entries.popitem(last=False)
                        self.bytes -= removed
        return value

    @staticmethod
    def _size(value):
        if isinstance(value, (tuple, list)):
            return sum(RunMediaCache._size(part) for part in value)
        if isinstance(value, bytes):
            return len(value)
        return len(json.dumps(value, ensure_ascii=False).encode())

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.bytes = 0
