"""Live permission, revision and deadline checks for every step of a run."""

import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from filemem.agent.evidence.file_stamp import stamp
from filemem.agent.limits import CONTROL_REVISION_CHECK_INTERVAL_SECONDS
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.runs.metrics import measured
from filemem.core.security import AccessScan, PREHASH_FAILED, filesystem_pass


class AccessGuard(RunService):
    """Live permission, revision and deadline checks for every step of a run."""

    @measured("control_polls")
    def check_control(self):
        """Poll cancellation each event and revision between stream chunks."""
        now = self.run.clock()
        if self.run.cancelled.is_set():
            raise FileMemError(
                "Agent run cancelled; draft discarded. Provider work already sent may still finish.",
                "cancelled",
                1,
            )
        if now >= self.run.deadline and not self.run.salvage_publication:
            raise FileMemError(
                "Agent time budget exhausted; draft discarded.",
                "budget_exhausted",
                1,
            )
        if now < self.run._next_control_revision_check_at:
            return
        # Buffered chunks neither read sources nor publish output: throttle only
        # revision polling, not per-chunk cancellation/deadline checks. Full checks
        # remain at send/tool/publication boundaries and before draft output.
        # Another question may be parsing or validating evidence under this
        # lock. Buffered provider events must not queue behind that work:
        # cancellation/deadline polling is local, while every disclosure and
        # publication boundary still performs its mandatory blocking check.
        # Retry revision sampling on the next interval if the lock is busy.
        self.run._next_control_revision_check_at = (
            self.run.clock() + CONTROL_REVISION_CHECK_INTERVAL_SECONDS
        )
        if not self.run.app.lock.acquire(blocking=False):
            return
        try:
            self.run.check(inputs=False)
        finally:
            self.run.app.lock.release()

    def _prehash_inputs(self):
        """Hash lineage/observation bytes before the application lock is taken.

        Content hashing of large sources under the shared lock serialized every
        concurrent question. Only *where* the bytes are hashed changes. Returns
        ``{"lineage": {path: entry}, "observations": {path: entry}}``; each
        validator owns its map and each entry is consumed by at most one item in
        the single following ``check`` pass on this thread. An entry
        ``(identity, digest)`` is used only if the no-follow stat identity
        observed under the lock is identical; otherwise that file is hashed
        under the lock as before. A read failure is recorded as
        ``(None, PREHASH_FAILED)`` and fails closed exactly like a failure
        under the lock. Paths are snapshotted in a short locked pass and read
        only when their run stamp is unchanged and current policy and OS access
        allow them. Every permission, binding and version decision stays in
        ``check``; nothing is retained after that pass.
        """
        groups = {"lineage": {}, "observations": {}}
        try:
            with self.run.metrics.locked(self.run.app.lock):
                for group, items, stamps in (
                    ("lineage", self.run.lineage, self.run.stamps),
                    ("observations", self.run.observations, self.run.observation_stamps),
                ):
                    sources = {}
                    for item_id, item in items.items():
                        locator = getattr(item, "locator", None)
                        if isinstance(locator, str) and locator.startswith("catalog:"):
                            continue
                        path = Path(item.path)
                        key = str(path)
                        if key in groups[group] or stamp(key) != stamps.get(item_id):
                            continue
                        if item.source_id not in sources:
                            sources[item.source_id] = self.run.app._source(item.source_id)
                        if (self.run.app._allowed(path, sources[item.source_id])
                                and os.access(path, os.R_OK, effective_ids=True)):
                            groups[group][key] = path
        except (FileMemError, OSError, UnicodeError, KeyError, TypeError):
            return None
        hashed = {"lineage": {}, "observations": {}}
        for group, targets in groups.items():
            for key, path in targets.items():
                if self.run.cancelled.is_set() or self.run.clock() >= self.run.deadline:
                    return hashed
                try:
                    before = identity(safe_stat(path))
                    digest = self.run.app._content_hash(path)
                    if identity(safe_stat(path)) != before:
                        raise OSError("changed while hashing")
                    hashed[group][key] = (before, digest)
                except (FileMemError, OSError, UnicodeError, ValueError):
                    hashed[group][key] = (None, PREHASH_FAILED)
        return hashed

    @contextmanager
    def prehashed_check(self):
        """Prepare one unlocked prehash for the next ``check(rehash=True)`` here.

        Use before acquiring the application lock around a mandatory rehash
        check. Nested or lock-holding callers get no prehash (their check
        rehashes under the lock as before).
        """
        if self.run.app.lock._is_owned() or self.run._prehash is not None:
            yield
            return
        self.run._prehash = (threading.get_ident(), self._prehash_inputs())
        try:
            yield
        finally:
            self.run._prehash = None

    def _take_prehash(self, rehash, inputs):
        if not (rehash and inputs):
            return None
        pending = self.run._prehash
        if pending is not None and pending[0] == threading.get_ident():
            self.run._prehash = None  # single use
            return pending[1]
        if not self.run.app.lock._is_owned():
            return self._prehash_inputs()
        return None

    @measured("checks")
    def check(self, rehash=False, filesystem=True, inputs=True):
        with filesystem_pass():
            return self._check_in_pass(rehash, filesystem, inputs)

    def _check_in_pass(self, rehash, filesystem, inputs):
        prehashed = self._take_prehash(rehash, inputs)
        with self.run.metrics.locked(self.run.app.lock):
            if (
                self.run.session_expires_at is not None
                and time.time() >= self.run.session_expires_at
            ):
                self.run.app.expire_sessions()
                raise FileMemError(
                    "Saved session expired; answer withheld. Start a new chat.",
                    "session_unavailable",
                    1,
                )
            if self.run.cancelled.is_set():
                raise FileMemError(
                    "Agent run cancelled; draft discarded. Provider work already sent may still finish.",
                    "cancelled",
                    1,
                )
            if self.run.clock() >= self.run.deadline and not self.run.salvage_publication:
                raise FileMemError(
                    "Agent time budget exhausted; draft discarded.",
                    "budget_exhausted",
                    1,
                )
            from filemem.runs.freshness import refresh
            refresh(self.run)
            if self.run.app.certification_snapshot() != self.run.certification_snapshot:
                raise FileMemError(
                    "Certification material changed during this run; answer withheld.",
                    "state_changed", 4,
                )
            if not inputs:
                return
            access = (
                AccessScan(self.run.app) if self.run.lineage or self.run.observations else None
            )
            validated = {}
            # Share only successful content checks inside this locked pass.
            # Never retain hashes or permission decisions across check calls.
            validated_observations = {}
            for item in self.run.lineage.values():
                self.run.app._validate_metadata_binding(item, validated=validated)
                if (
                    stamp(item.path) != self.run.stamps[item.id]
                    or not os.access(item.path, os.R_OK, effective_ids=True)
                    or not access.allowed(Path(item.path), item.source_id)
                ):
                    raise FileMemError(
                        "Evidence changed or access was revoked.", "stale_evidence", 4
                    )
                if rehash:
                    self.run.app._validate_evidence(
                        item, validated=validated,
                        prehashed=(prehashed or {}).get("lineage"),
                    )
            for item in self.run.observations.values():
                self.run.app._validate_metadata_binding(item, validated=validated)
                if (
                    stamp(item.path) != self.run.observation_stamps.get(item.id)
                    or not os.access(item.path, os.R_OK, effective_ids=True)
                    or not access.allowed(Path(item.path), item.source_id)
                ):
                    raise FileMemError(
                        "Image observation changed or access was revoked.",
                        "stale_evidence",
                        4,
                    )
                if rehash:
                    path = Path(item.path)
                    key = (item.path, item.version)
                    try:
                        before = identity(safe_stat(path))
                        if key in validated_observations:
                            unchanged = before == validated_observations[key]
                        else:
                            early = (prehashed or {}).get("observations", {}).pop(
                                str(path), None
                            )
                            if early is not None and early[1] is PREHASH_FAILED:
                                raise OSError("Observation prehash failed.")
                            current = (
                                early[1] if early is not None and early[0] == before
                                else self.run.app._content_hash(path)
                            )
                            unchanged = (
                                identity(safe_stat(path)) == before
                                and current == item.version
                            )
                        if not unchanged:
                            raise FileMemError(
                                "Observation source changed; inspect again.",
                                "stale_evidence",
                                4,
                            )
                    except (OSError, UnicodeError) as exc:
                        raise FileMemError(
                            "Observation source is unavailable; inspect again.",
                            "stale_evidence",
                            4,
                        ) from exc
                    validated_observations[key] = before
            if filesystem:
                self.run.filesystem.check(rehash=rehash)

    @contextmanager
    def authorize_send(self):
        with self.run.prehashed_check(), self.run.metrics.locked(self.run.app.lock):
            self.run.check(rehash=True)
            self.run.app._authorize_disclosure(
                self.run.settings,
                [
                    *self.run.lineage.values(),
                    *self.run.filesystem.observations.values(),
                    *self.run.observations.values(),
                ],
                self.run.used_memory,
            )
            yield
