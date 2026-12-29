"""Source registration, access rules and reconciliation."""

import json
import os
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.core.security import DEFAULT_EXCLUDES, absolute, eligible, filesystem_pass, no_links, within
from filemem.app.limits import (
    INDEX_BATCH_FILES,
    MAX_SCOPED_PATHS,
    MAX_SOURCE_FILES,
)


def _path_rules_ok(path, denies, state):
    """Hide FileMem's own state and denied folders from the folder picker."""
    return eligible(path, path, denies, state)


class SourceUseCases:
    """Source registration, access rules and reconciliation."""

    def sources(self):
        with self.lock:
            return self._rows("SELECT * FROM sources ORDER BY root")

    def _denies(self):
        return [Path(r[0]) for r in self.store.db.execute("SELECT path FROM denies")]

    def _source_denies(self, source_id):
        return [
            Path(r[0])
            for r in self.store.db.execute(
                "SELECT path FROM source_exclusions WHERE source_id=?", (source_id,)
            )
        ]

    def _allowed(self, path: Path, source: dict) -> bool:
        return bool(source["active"]) and eligible(
            path,
            Path(source["root"]),
            self._denies() + self._source_denies(source["id"]),
            self.root,
            json.loads(source["excludes"]),
        )

    def folders(self, path: str = ""):
        """List the subfolders of PATH (default: home) so an owner can pick one to add.

        Only folder names are returned, never files or contents. Hidden folders,
        FileMem's own state and denied paths are left out; listing stops after a
        fixed number of entries.
        """
        home = Path.home()
        current = absolute(path) if path else home
        if not current.is_dir():
            raise FileMemError("That folder does not exist.", "not_found", 1)
        denies = self._denies()
        added = {Path(row["root"]) for row in self.sources() if row.get("active")}
        names, truncated = [], False
        try:
            with os.scandir(current) as entries:
                for count, entry in enumerate(entries):
                    if count >= 5000 or len(names) >= 500:
                        truncated = True
                        break
                    if entry.name.startswith("."):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            names.append(entry.name)
                    except OSError:
                        continue
        except OSError as exc:
            raise FileMemError("FileMem cannot open that folder.", "permission_denied", 4) from exc
        rows = []
        with filesystem_pass():
            for name in sorted(names, key=str.casefold):
                child = current / name
                if not _path_rules_ok(child, denies, self.root):
                    continue
                rows.append({"name": name, "path": str(child), "added": child in added})
        shortcuts = [{"name": "Home", "path": str(home)}]
        for name in ("Documents", "Desktop", "Downloads", "Pictures", "Music", "Videos"):
            if (home / name).is_dir():
                shortcuts.append({"name": name, "path": str(home / name)})
        reason = None
        if current in added:
            reason = "already_added"
        elif any(within(current, root) or within(root, current) for root in added):
            reason = "overlaps_added"
        elif current in {Path("/"), home}:
            reason = "too_broad"
        elif not (no_links(current) and eligible(current, current, denies, self.root)):
            reason = "not_allowed"
        return {
            "path": str(current),
            "parent": str(current.parent) if current != current.parent else None,
            "home": str(home),
            "folders": rows,
            "truncated": truncated,
            "addable": reason is None,
            "reason": reason,
            "added": current in added,
            "shortcuts": shortcuts,
        }

    def add(self, path: str, excludes: list[str] | None = None, wait: bool = True):
        root = absolute(path)
        if (
            not root.exists()
            or not no_links(root)
            or not (root.is_file() or root.is_dir())
        ):
            raise FileMemError(
                "Select an existing regular file or directory without symlink components."
            )
        if root == Path("/") or root == Path.home():
            raise FileMemError(
                "Select a specific documents folder, not the filesystem or home root."
            )
        if not eligible(root, root, self._denies(), self.root):
            raise FileMemError(
                "Source is excluded by a deny or secret/state protection rule.",
                "permission_denied",
                4,
            )
        if any(
            part in {".ssh", ".aws", ".azure", ".git", ".venv"} for part in root.parts
        ):
            raise FileMemError(
                "Credential and application-internal folders cannot be sources.",
                "permission_denied",
                4,
            )
        excludes = excludes or []
        if len(excludes) > 50 or any(
            not isinstance(p, str) or not p or len(p) > 200 for p in excludes
        ):
            raise FileMemError("Use at most 50 short source-relative exclusion patterns.")
        with self.lock, self.store.db:
            for source in self.sources():
                other = Path(source["root"])
                if (
                    root == other
                    and source["active"]
                    and json.loads(source["excludes"]) == excludes
                ):
                    return {
                        "source_id": source["id"],
                        "root": str(root),
                        "state": "already_registered",
                    }
                if within(root, other) or within(other, root):
                    raise FileMemError(
                        "Source overlaps an existing registration, including detached sources. Use another state root for a fresh workspace."
                    )
            source_id = uuid.uuid4().hex
            self.store.db.execute(
                "INSERT INTO sources VALUES(?, ?, 1, ?, NULL)",
                (source_id, str(root), json.dumps(excludes)),
            )
            self._changed()
            job_id = self.jobs.enqueue(source_id) if not wait else None
        return {
            "source_id": source_id,
            "root": str(root),
            **(
                {"job_id": job_id, "state": "queued"}
                if not wait
                else {"index": self.index(source_id)}
            ),
        }

    def schedule_index(self, source_id: str | None = None, paths: list[str] | None = None):
        if paths is not None and source_id is None:
            raise FileMemError("Scoped reindex requires a source_id.", "invalid_input", 2)
        with self.lock, self.store.db:
            selected = [self._source(source_id)] if source_id else self.sources()
            jobs = []
            for source in selected:
                if not source["active"]:
                    continue
                rel = None
                if paths is not None:
                    scoped = self._scoped_paths(source, paths)
                    rel = [
                        p.relative_to(Path(source["root"])).as_posix() for p in scoped
                    ]
                    jobs.append(self.jobs.enqueue(source["id"], rel))
                    continue
                # Full-source jobs are split into bounded scopes.  This keeps
                # memory, cancellation and provider-failure blast radius
                # bounded on large corpora while preserving deterministic walk
                # order and the same per-file extraction policy.
                root = Path(source["root"])
                existing = self.store.db.execute(
                    "SELECT id FROM jobs WHERE source_id=? AND state IN ('queued','running') LIMIT 1",
                    (source["id"],),
                ).fetchone()
                if existing is not None:
                    # Preserve the historical full-scope supersession contract
                    # when a scoped job is already queued/running.
                    jobs.append(self.jobs.enqueue(source["id"], None))
                    continue
                if root.is_file():
                    batches = [[root]]
                elif root.is_dir() and no_links(root):
                    batches, batch = [], []
                    for path in self._permitted_walk(root, source):
                        batch.append(path)
                        if len(batch) >= INDEX_BATCH_FILES:
                            batches.append(batch)
                            batch = []
                    if batch:
                        batches.append(batch)
                else:
                    batches = []
                for batch in batches:
                    rel = [p.relative_to(root).as_posix() for p in batch]
                    jobs.append(self.jobs.enqueue(source["id"], rel, coalesce=False))
            return {"jobs": jobs}

    def _permitted_walk(self, root, source, cancelled=None):
        """Bounded generator over permitted regular files; no bodies are read."""
        for directory, dirs, files in os.walk(root, followlinks=False):
            if cancelled is not None and cancelled.is_set():
                return
            dirs[:] = sorted(
                d for d in dirs if self._allowed(Path(directory) / d, source)
            )
            for name in sorted(files):
                yield Path(directory) / name

    def reconcile_once(self, cancelled=None):
        """One metadata-only reconciliation pass; enqueues scoped jobs only.

        The watcher holds no extra authority: it diffs permitted files against
        the catalog and asks the durable queue to revalidate changed paths. It
        never adds, resumes or resurrects a source, never parses or publishes,
        and never grants access. Returns the observed poll interval in seconds.
        """
        with self.lock:
            settings = self.store.settings()
            interval = settings["ingestion.watch.poll_seconds"]
            if not settings["ingestion.watch"]:
                self.watch_state.update(
                    {"last_pass": None, "next_pass": None, "degraded": None}
                )
                return interval
            selected = self.sources()
        observed = datetime.now(timezone.utc).isoformat()
        degraded = None
        for source in selected:
            if cancelled is not None and cancelled.is_set():
                degraded = "cancelled"
                break
            if not source["active"]:
                continue
            with self.lock:
                pending = self.store.db.execute(
                    "SELECT 1 FROM jobs WHERE source_id=? AND state IN ('queued','running') LIMIT 1",
                    (source["id"],),
                ).fetchone()
                if pending is not None:
                    continue
                rows = self._rows(
                    "SELECT path, metadata FROM file_catalog WHERE source_id=?",
                    (source["id"],),
                )
            known = {}
            for row in rows:
                try:
                    known[row["path"]] = tuple(
                        json.loads(row["metadata"])["signature"]
                    )
                except (KeyError, ValueError, TypeError):
                    continue
            root = Path(source["root"])
            if root.is_file():
                candidates = iter([root])
            elif root.is_dir() and no_links(root):
                candidates = self._permitted_walk(root, source, cancelled)
            else:
                continue
            seen, changed, overflow = set(), [], False
            try:
                for path in candidates:
                    if cancelled is not None and cancelled.is_set():
                        break
                    if not self._allowed(path, source):
                        continue
                    try:
                        info = safe_stat(path)
                    except OSError:
                        continue
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        continue
                    absolute = str(path)
                    seen.add(absolute)
                    if known.get(absolute) != identity(info):
                        changed.append(path)
                        if len(changed) > MAX_SCOPED_PATHS or len(seen) > MAX_SOURCE_FILES:
                            overflow = True
                            break
            except OSError:
                degraded = "source_unreadable"
                continue
            if not overflow:
                for absolute in known:
                    if absolute in seen:
                        continue
                    path = Path(absolute)
                    if not self._allowed(path, source):
                        continue
                    changed.append(path)
                    if len(changed) > MAX_SCOPED_PATHS:
                        overflow = True
                        break
            if cancelled is not None and cancelled.is_set():
                break
            if overflow:
                self.schedule_index(source["id"])
            elif changed:
                self.schedule_index(
                    source["id"],
                    paths=[p.relative_to(root).as_posix() for p in changed],
                )
        with self.lock:
            self.watch_state["last_pass"] = observed
            self.watch_state["degraded"] = degraded
        return interval

    def remove(self, source_id: str, path: str | None = None):
        if path is not None:
            return self.exclude_source_path(source_id, path)
        with self.lock, self.store.db:
            self._source(source_id)
            self.store.db.execute(
                "UPDATE sources SET active=0, cloud_url=NULL WHERE id=?", (source_id,)
            )
            self.store.db.execute("DELETE FROM audio_grants WHERE source_id=?", (source_id,))
            self.store.db.execute("DELETE FROM vision_grants WHERE source_id=?", (source_id,))
            self.store.db.execute("DELETE FROM evidence_sets WHERE source_id=?", (source_id,))
            self.store.db.execute(
                "DELETE FROM observation_manifests WHERE source_id=?", (source_id,)
            )
            self.store.db.execute(
                "DELETE FROM video_observations WHERE source_id=?", (source_id,)
            )
            self.store.db.execute(
                "DELETE FROM video_memory_nodes WHERE source_id=?", (source_id,)
            )
            self.store.db.execute(
                "DELETE FROM image_observations WHERE source_id=?", (source_id,)
            )
            self._changed()
        return {
            "source_id": source_id,
            "state": "detached",
            "originals_changed": False,
            "note": "Access revoked. Indexed bytes remain in local state; this is not a purge.",
        }

    def source_rules(self, source_id: str):
        with self.lock:
            source = self._source(source_id)
            return {
                "source": source,
                "revision": self.store.revision(),
                "rules": [
                    dict(row)
                    for row in self.store.db.execute(
                        "SELECT id, path FROM source_exclusions WHERE source_id=? ORDER BY path",
                        (source_id,),
                    )
                ],
            }

    def exclude_source_path(self, source_id: str, path: str):
        if (
            not isinstance(path, str)
            or not path
            or len(path) > 1000
            or path.startswith(("/", "~"))
            or "\\" in path
            or any(ord(c) < 32 for c in path)
            or ".." in Path(path).parts
        ):
            raise FileMemError(
                "Use a source-relative file/subfolder path without traversal."
            )
        with self.lock, self.store.db:
            source = self._source(source_id)
            root = Path(source["root"])
            target = root / path
            if target == root or not within(target, root):
                raise FileMemError("Use remove SOURCE_ID to detach the entire source.")
            self.store.db.execute(
                "INSERT OR IGNORE INTO source_exclusions VALUES(?, ?, ?)",
                (uuid.uuid4().hex, source_id, str(target)),
            )
            rule = self.store.db.execute(
                "SELECT id FROM source_exclusions WHERE source_id=? AND path=?",
                (source_id, str(target)),
            ).fetchone()[0]
            # Excluding a subtree revokes access to any derived media
            # observations in that subtree. Do not retain model-generated
            # content merely because the source itself remains attached.
            for table in ("image_observations", "video_observations", "video_memory_nodes"):
                rows = self.store.db.execute(
                    f"SELECT id, path FROM {table} WHERE source_id=?", (source_id,)
                ).fetchall()
                ids = [row["id"] for row in rows if within(Path(row["path"]), target)]
                if ids:
                    self.store.db.executemany(
                        f"DELETE FROM {table} WHERE id=?", ((item,) for item in ids)
                    )
            manifest_rows = self.store.db.execute(
                "SELECT id, path FROM observation_manifests WHERE source_id=?",
                (source_id,),
            ).fetchall()
            self.store.db.executemany(
                "DELETE FROM observation_manifests WHERE id=?",
                ((row["id"],) for row in manifest_rows if within(Path(row["path"]), target)),
            )
            # Set membership certificates can include excluded files and must
            # be rebuilt after the access boundary changes.
            self.store.db.execute(
                "DELETE FROM evidence_sets WHERE source_id=?", (source_id,)
            )
            self._changed()
            return {
                "source_id": source_id,
                "rule_id": rule,
                "path": path,
                "state": "excluded",
                "originals_changed": False,
                "purged": True,
            }

    def restore_source_path(self, source_id: str, rule_id: str, expected_revision: int):
        with self.lock, self.store.db:
            source = self._source(source_id)
            if expected_revision != self.store.revision():
                raise FileMemError(
                    "Source policy changed; review again.", "state_changed", 4
                )
            if not source["active"]:
                raise FileMemError(
                    "Reactivate the detached source separately.", "permission_denied", 4
                )
            row = self.store.db.execute(
                "SELECT path FROM source_exclusions WHERE id=? AND source_id=?",
                (rule_id, source_id),
            ).fetchone()
            if row is None:
                raise FileMemError("Exclusion rule not found.")
            self.store.db.execute(
                "DELETE FROM source_exclusions WHERE id=?", (rule_id,)
            )
            # Access expansion never implicitly extends a prior remote grant.
            self.store.db.execute(
                "UPDATE sources SET cloud_url=NULL WHERE id=?", (source_id,)
            )
            self.store.db.execute("DELETE FROM audio_grants WHERE source_id=?", (source_id,))
            self.store.db.execute("DELETE FROM vision_grants WHERE source_id=?", (source_id,))
            self.store.db.execute("DELETE FROM evidence_sets WHERE source_id=?", (source_id,))
            self.store.db.execute(
                "DELETE FROM video_observations WHERE source_id=?", (source_id,)
            )
            self.store.db.execute(
                "DELETE FROM video_memory_nodes WHERE source_id=?", (source_id,)
            )
            self.store.db.execute(
                "DELETE FROM image_observations WHERE source_id=?", (source_id,)
            )
            self._changed()
            return {
                "source_id": source_id,
                "removed_rule": rule_id,
                "effective_access": self._allowed(
                    Path(row[0]), self._source(source_id)
                ),
                "remote_approval_cleared": True,
                "index_required": True,
            }

    def activate_source(self, source_id: str, expected_revision: int):
        with self.lock, self.store.db:
            source = self._source(source_id)
            if expected_revision != self.store.revision():
                raise FileMemError(
                    "Source policy changed; review again.", "state_changed", 4
                )
            root = Path(source["root"])
            if (
                not root.exists()
                or not (root.is_file() or root.is_dir())
                or not eligible(
                    root,
                    root,
                    self._denies(),
                    self.root,
                    json.loads(source["excludes"]),
                )
            ):
                raise FileMemError(
                    "Source root is unavailable or denied.", "permission_denied", 4
                )
            self.store.db.execute(
                "UPDATE sources SET active=1, cloud_url=NULL WHERE id=?", (source_id,)
            )
            self.store.db.execute("DELETE FROM audio_grants WHERE source_id=?", (source_id,))
            self.store.db.execute("DELETE FROM vision_grants WHERE source_id=?", (source_id,))
            self.store.db.execute("DELETE FROM evidence_sets WHERE source_id=?", (source_id,))
            self.store.db.execute(
                "DELETE FROM video_observations WHERE source_id=?", (source_id,)
            )
            self.store.db.execute(
                "DELETE FROM video_memory_nodes WHERE source_id=?", (source_id,)
            )
            self.store.db.execute(
                "DELETE FROM image_observations WHERE source_id=?", (source_id,)
            )
            self._changed()
            return {
                "source_id": source_id,
                "state": "active",
                "remote_approval_cleared": True,
                "index_required": True,
            }

    def _source(self, source_id):
        row = self.store.db.execute(
            "SELECT * FROM sources WHERE id=?", (source_id,)
        ).fetchone()
        if row is None:
            raise FileMemError("Source not found.")
        return dict(row)

    def permissions(self):
        with self.lock:
            return {
                "default": "deny",
                "deny_paths": [str(p) for p in self._denies()],
                "default_excludes": DEFAULT_EXCLUDES,
                "sources": self.sources(),
                "follow_symlinks": False,
                "originals_read_only": True,
            }

    def deny(self, path: str):
        with self.lock, self.store.db:
            self.store.db.execute(
                "INSERT OR IGNORE INTO denies VALUES(?)", (str(absolute(path)),)
            )
            self._changed()
        return {"denied": str(absolute(path)), "history_invalidated": True}

    def check(self, path: str):
        path = absolute(path)
        with self.lock:
            return {
                "path": str(path),
                "allowed": any(self._allowed(path, s) for s in self.sources()),
                "note": "Policy check only; no file content read. OS access is checked when opening.",
            }
