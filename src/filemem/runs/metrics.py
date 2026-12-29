"""Bounded local diagnostics; never store model/tool content or budget clocks."""

from contextlib import contextmanager
from functools import wraps
import copy
import time


def measured(stage):
    """Instrument synchronous run methods without changing their exceptions."""
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            with self.metrics.stage(stage):
                return function(self, *args, **kwargs)
        return wrapped
    return decorate


class _LockScope:
    """Reusable, allocation-free timing wrapper around a (re-entrant) lock.

    State lives in the owning RunMetrics and is only mutated while the lock is
    held, so it is serialized by the lock itself. Only the outermost
    acquisition is counted; nested re-entrant acquisitions add no wait/hold.
    """

    __slots__ = ("metrics", "lock")

    def __init__(self, metrics, lock):
        self.metrics = metrics
        self.lock = lock

    def __enter__(self):
        metrics = self.metrics
        clock = metrics.clock
        requested = clock()
        self.lock.acquire()
        try:
            if metrics._lock_depth == 0:
                acquired = clock()
                entry = metrics.locks
                waited = max(0.0, acquired - requested)
                entry["acquisitions"] += 1
                entry["wait_seconds"] += waited
                if waited > entry["max_wait_seconds"]:
                    entry["max_wait_seconds"] = waited
                metrics._lock_acquired_at = acquired
            metrics._lock_depth += 1
        except BaseException:
            self.lock.release()
            raise
        return self

    def __exit__(self, *exc):
        metrics = self.metrics
        try:
            metrics._lock_depth -= 1
            if metrics._lock_depth == 0:
                held = max(0.0, metrics.clock() - metrics._lock_acquired_at)
                entry = metrics.locks
                entry["hold_seconds"] += held
                if held > entry["max_hold_seconds"]:
                    entry["max_hold_seconds"] = held
        finally:
            self.lock.release()
        return False


class RunMetrics:
    STAGES = ("checks", "control_polls", "context_compaction", "tools")

    def __init__(self, clock=None):
        self.clock = clock or time.perf_counter
        self.started = self.clock()
        self.stages = {name: {"count": 0, "seconds": 0.0} for name in self.STAGES}
        self.attempts = []
        self.omitted_attempts = 0
        # Aggregate wait/hold of the global Application.lock taken on behalf of
        # this run. Content-free; stages that include lock waits stay unchanged.
        self.locks = {"acquisitions": 0, "wait_seconds": 0.0, "hold_seconds": 0.0,
                      "max_wait_seconds": 0.0, "max_hold_seconds": 0.0}
        self._lock_depth = 0
        self._lock_acquired_at = 0.0
        self._scope = None

    def locked(self, lock):
        """Return a context manager that times acquisition and hold of ``lock``."""
        scope = self._scope
        if scope is None or scope.lock is not lock:
            scope = self._scope = _LockScope(self, lock)
        return scope

    @contextmanager
    def lock_released(self):
        """Close the current hold while a Condition wait releases the lock.

        Call only while holding the measured lock. A Condition wait releases
        the whole RLock recursion, so the time spent waiting is not hold time,
        and worker threads that acquire the lock meanwhile are outermost
        acquisitions of their own. The saved depth is restored on return.
        """
        depth = self._lock_depth
        if depth:
            held = max(0.0, self.clock() - self._lock_acquired_at)
            entry = self.locks
            entry["hold_seconds"] += held
            if held > entry["max_hold_seconds"]:
                entry["max_hold_seconds"] = held
            self._lock_depth = 0
        try:
            yield
        finally:
            # The caller owns the lock again here (Condition re-acquired it).
            self._lock_depth = depth
            if depth:
                self._lock_acquired_at = self.clock()

    @contextmanager
    def stage(self, name):
        entry = self.stages[name]
        started = self.clock()
        try:
            yield
        finally:
            entry["count"] += 1
            entry["seconds"] += max(0.0, self.clock() - started)

    def iterate(self, stream):
        """Time next() only, not downstream rendering or checks between yields."""
        entry = {"gateway_iteration_seconds": 0.0,
                 "first_visible_event_seconds": None, "events": 0,
                 "answer_characters": 0, "status": "interrupted"}
        if len(self.attempts) < 50:
            self.attempts.append(entry)
        else:
            self.omitted_attempts += 1
        iterator = iter(stream)
        while True:
            started = self.clock()
            try:
                event = next(iterator)
            except StopIteration:
                entry["status"] = "completed"
                return
            except Exception:
                entry["status"] = "error"
                raise
            finally:
                entry["gateway_iteration_seconds"] += max(0.0, self.clock() - started)
            entry["events"] += 1
            if isinstance(event, str):
                entry["answer_characters"] += len(event)
            if entry["first_visible_event_seconds"] is None:
                entry["first_visible_event_seconds"] = entry["gateway_iteration_seconds"]
            yield event

    def snapshot(self):
        return copy.deepcopy({
            "version": 1, "scope": "current_run",
            "elapsed_seconds": max(0.0, self.clock() - self.started),
            "stages": self.stages, "locks": self.locks,
            "answering_attempts": self.attempts,
            "omitted_attempts": self.omitted_attempts,
        })
