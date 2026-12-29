"""File catalog projection and source-metadata bindings."""

import hashlib
import json
import os
import stat
from pathlib import Path
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.core.security import absolute, eligible, hash_file
from filemem.app.limits import (
    MAX_SOURCE_FILES,
)


class CatalogUseCases:
    """File catalog projection and source-metadata bindings."""

    def catalog(self, source_id: str | None = None, limit: int = 50):
        """Owner metadata inspection; never disclose stale or denied snapshots."""
        if type(limit) is not int or not 1 <= limit <= 500:
            raise FileMemError("Catalog limit must be 1–500.")
        with self.lock:
            from filemem.files.directory_catalog import summarize_directories
            selected = [self._source(source_id)] if source_id else self.sources()
            metadata_validated = {}
            result, skipped, file_truncated = [], 0, False
            directories, directory_unavailable, summary_truncated = [], 0, False
            sources_without_snapshot = 0
            considered = directory_considered = 0
            duplicate_rows = []
            for source in selected:
                summary_files = []
                for row in self.store.db.execute(
                    "SELECT * FROM file_catalog WHERE source_id=? ORDER BY path",
                    (source["id"],),
                ):
                    if considered >= MAX_SOURCE_FILES:
                        summary_truncated = True
                        break
                    considered += 1
                    path, metadata = Path(row["path"]), json.loads(row["metadata"])
                    try:
                        valid = (
                            self._allowed(path, source)
                            and os.access(path, os.R_OK, effective_ids=True)
                            and identity(safe_stat(path))
                            == tuple(metadata["signature"])
                            and self._source_metadata_current(metadata, validated=metadata_validated)
                        )
                    except OSError:
                        valid = False
                    if not valid:
                        skipped += 1
                        continue
                    relative = path.relative_to(Path(source["root"])).as_posix()
                    summary_files.append({"path": relative, "metadata": metadata})
                    duplicate_rows.append((row["id"], metadata))
                    if len(result) == limit:
                        file_truncated = True
                        continue
                    metadata.pop("signature")
                    result.append(
                        {
                            "id": row["id"],
                            "source_id": source["id"],
                            "path": relative,
                            **metadata,
                            "status": row["status"],
                            "reason": row["reason"],
                        }
                    )
                observed = []
                snapshot_rows = 0
                for position, row in enumerate(self.store.db.execute(
                    "SELECT path, metadata FROM directory_catalog WHERE source_id=? ORDER BY path LIMIT ?",
                    (source["id"], MAX_SOURCE_FILES + 1),
                )):
                    snapshot_rows += 1
                    if position == MAX_SOURCE_FILES or directory_considered >= MAX_SOURCE_FILES:
                        summary_truncated = True
                        break
                    directory_considered += 1
                    path = Path(row["path"])
                    try:
                        metadata = json.loads(row["metadata"])
                        valid = (self._allowed(path, source)
                                 and os.access(path, os.R_OK | os.X_OK, effective_ids=True)
                                 and identity(safe_stat(path)) == tuple(metadata["signature"]))
                    except (OSError, ValueError, KeyError, TypeError):
                        valid = False
                    if not valid:
                        directory_unavailable += 1
                        continue
                    summary_truncated |= bool(metadata.get("scan_truncated"))
                    observed.append(path.relative_to(Path(source["root"])).as_posix())
                if observed:
                    directories.extend(summarize_directories(source["id"], observed, summary_files))
                if not snapshot_rows and self._allowed(Path(source["root"]), source):
                    try:
                        sources_without_snapshot += int(stat.S_ISDIR(safe_stat(Path(source["root"])).st_mode))
                    except OSError:
                        pass
            from filemem.files.catalog_duplicates import BASIS as DUPLICATE_BASIS, group_duplicates
            relations = group_duplicates(duplicate_rows)
            for item in result:
                item.update(relations[item["id"]])
            self._project_offline_places(result)
            return {"files": result, "truncated": file_truncated or summary_truncated,
                    "duplicate_coverage": {**DUPLICATE_BASIS,
                        "rows_considered": len(duplicate_rows),
                        "scan_truncated": summary_truncated},
                    "unavailable": skipped, "directories": directories[:limit],
                    "directories_truncated": len(directories) > limit or summary_truncated,
                    "directory_coverage": {"basis": "live_valid_published_catalog_subset",
                        "file_rows_considered": considered, "unavailable": directory_unavailable,
                        "file_rows_unavailable": skipped, "scan_truncated": summary_truncated,
                        "sources_without_snapshot": sources_without_snapshot,
                        "complete_inventory": False,
                        "time_basis": "explicit_source_created_and_modified_at",
                        "workbook_dependencies_revalidated": True,
                        "workbook_revalidation_scope": "matched assertions and resolved miss/ambiguity; unavailable profiles remain unknown"}}

    def _project_offline_places(self, rows):
        """Fill ``place`` from the configured gazetteer for rows with known coordinates.

        Projection time, not index time: the label is derived from the file as
        it is now, so editing or removing the gazetteer can never leave a stale
        cached place.  Source assertions (workbook place) are never replaced.
        """
        configured = str(self.store.settings().get("ingestion.catalog.gazetteer_path", "")).strip()
        if not configured:
            return
        from filemem.files.catalog_gazetteer import RADIUS_KM, load_gazetteer, nearest_place
        gazetteer = None
        try:
            (path,) = self._metadata_parser_paths([configured])
            info = safe_stat(Path(path))
            key = (path, info.st_size, info.st_mtime_ns)
            cached = getattr(self, "_gazetteer_cache", None)
            if cached is not None and cached[0] == key:
                gazetteer = cached[1]
            else:
                gazetteer = load_gazetteer(path)
                self._gazetteer_cache = (key, gazetteer)
        except (FileMemError, OSError, ValueError):
            gazetteer = None
        for row in rows:
            lat, lon = row.get("gps_lat"), row.get("gps_lon")
            if row.get("place") is not None or lat is None or lon is None:
                continue
            if gazetteer is None:
                row["place_provenance"] = {"status": "unavailable", "reason": "gazetteer_unreadable"}
                continue
            found = nearest_place(gazetteer, lat, lon)
            if found is None:
                row["place_provenance"] = {"status": "unavailable",
                                           "reason": "no_gazetteer_place_within_radius",
                                           "gazetteer_sha256": gazetteer.sha256, "radius_km": RADIUS_KM}
                continue
            row["place"] = found["name"]
            row["place_provenance"] = {
                "status": "derived_offline", "method": "nearest_gazetteer_place",
                "producer": "builtin.catalog_gazetteer", "version": "1",
                "gazetteer_sha256": gazetteer.sha256, "geonameid": found["geonameid"],
                "country": found["country"], "distance_km": found["distance_km"],
                "radius_km": RADIUS_KM,
                "coordinates_source": (row.get("location_provenance") or {}).get("method"),
                "note": "derived label for coordinates, not a source assertion about the file"}

    @staticmethod
    def _metadata_profile_digest(paths):
        return hashlib.sha256(json.dumps([str(absolute(p)) for p in paths],
            separators=(",", ":")).encode()).hexdigest()

    def _metadata_parser_paths(self, paths):
        with self.lock:
            result = tuple(absolute(p) for p in paths)
            if any(not eligible(p, Path(p.anchor), self._denies(), self.root) for p in result):
                raise FileMemError("Configured metadata access denied.", "permission_denied", 4)
            return tuple(str(p) for p in result)

    def _source_metadata_current(self, metadata, validated=None):
        """Check every input to a matched workbook assertion, never grant access.

        Only the caller's current validation pass may share successful digests.
        Every reuse still checks live policy, readability and no-follow identity.
        """
        if not isinstance(metadata, dict):
            return False
        status = metadata.get("source_metadata_match")
        if status != "matched":
            if any(metadata.get(key) for key in (
                    "source_created_at", "source_modified_at", "source_metadata_sha256", "source_metadata_workbook")):
                return False
            if status not in {"miss", "ambiguous"}:
                return True
        paths = tuple(p for p in self.store.settings().get("ingestion.parser_metadata_files", "").splitlines() if p.strip())
        inputs = metadata.get("source_metadata_inputs")
        if (not paths or metadata.get("source_metadata_profile_sha256") != self._metadata_profile_digest(paths)
                or not isinstance(inputs, list) or len(inputs) != len(paths)):
            return False
        matched = [r.get("sha256") for r in inputs if isinstance(r, dict)
                   and r.get("name") == metadata.get("source_metadata_workbook")]
        if status == "matched" and (len(matched) != 1 or matched[0] != metadata.get("source_metadata_sha256")):
            return False
        cache = {} if validated is None else validated
        try:
            for value, recorded in zip(paths, inputs):
                path = absolute(value)
                if (not isinstance(recorded, dict) or recorded.get("name") != path.name
                        or not eligible(path, Path(path.anchor), self._denies(), self.root)
                        or not os.access(path, os.R_OK, effective_ids=True)):
                    return False
                before = identity(safe_stat(path))
                key = ("metadata-workbook", str(path), before)
                if key not in cache:
                    cache[key] = hash_file(path, max_bytes=16 * 1024 * 1024)
                if (cache[key] != recorded.get("sha256") or identity(safe_stat(path)) != before
                        or not eligible(path, Path(path.anchor), self._denies(), self.root)
                        or not os.access(path, os.R_OK, effective_ids=True)):
                    return False
            return True
        except (OSError, UnicodeError, ValueError, FileMemError):
            return False

    def _source_metadata_binding(self, source_id, path, *, validated=None):
        with self.lock:
            source = self._source(source_id)
            candidate = absolute(path)
            if not self._allowed(candidate, source):
                raise FileMemError("Metadata source access denied.", "permission_denied", 4)
            row = self.store.db.execute("SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                                        (source_id, str(candidate))).fetchone()
            metadata = json.loads(row[0]) if row else {}
            if not self._source_metadata_current(metadata, validated=validated):
                raise FileMemError("Source metadata changed; explicitly reindex.", "stale_evidence", 4)
            if metadata.get("source_metadata_match") != "matched":
                return None
            return {key: metadata[key] for key in ("source_metadata_match", "source_metadata_profile_sha256",
                "source_metadata_inputs", "source_metadata_workbook", "source_metadata_sha256")}

    def _path_metadata_current(self, source_id, path, validated=None):
        row = self.store.db.execute("SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                                    (source_id, str(path))).fetchone()
        return row is None or self._source_metadata_current(json.loads(row[0]), validated=validated)

    def _validate_metadata_binding(self, item, *, validated=None):
        """Recheck catalog and frozen observation dependencies before reuse/send."""
        row = self.store.db.execute("SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                                    (item.source_id, item.path)).fetchone()
        if row and not self._source_metadata_current(json.loads(row[0]), validated=validated):
            raise FileMemError("Source metadata changed; explicitly reindex.", "stale_evidence", 4)
        records = self.store.db.execute("SELECT fields FROM evidence_units WHERE id=? UNION ALL "
            "SELECT metadata FROM observations WHERE evidence_id=?", (item.id, item.id)).fetchall()
        for record in records:
            try:
                fields = json.loads(record[0] or "{}")
            except (TypeError, ValueError) as exc:
                raise FileMemError("Observation metadata lineage is malformed.", "stale_evidence", 4) from exc
            if not isinstance(fields, dict):
                raise FileMemError("Observation metadata lineage is malformed.", "stale_evidence", 4)
            binding = fields.get("source_metadata_binding")
            if ((binding is None and ":source-metadata:" in str(fields.get("context") or ""))
                    or (binding is not None and (not isinstance(binding, dict) or binding.get("source_metadata_match") != "matched"
                        or not self._source_metadata_current(binding, validated=validated)))):
                raise FileMemError("Observation metadata lineage changed or is incomplete.", "stale_evidence", 4)

    def _source_file_metadata(self, source_id: str, path: str | Path) -> dict:
        """Return explicitly configured, live-valid source timestamps for one file."""
        with self.lock:
            source = self._source(source_id)
            root = Path(source["root"])
            candidate = Path(path)
            if not candidate.is_absolute():
                candidate = root / candidate
            candidate = absolute(candidate)
            if not self._allowed(candidate, source):
                return {}
            try:
                info = safe_stat(candidate)
            except OSError:
                return {}
            row = self.store.db.execute(
                "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                (source_id, str(candidate)),
            ).fetchone()
            if row is None:
                return {}
            metadata = json.loads(row["metadata"])
            if (tuple(metadata.get("signature", ())) != identity(info)
                    or not self._source_metadata_current(metadata)):
                return {}
            return {
                key: metadata[key]
                for key in (
                    "source_created_at", "source_modified_at",
                    "source_metadata_workbook", "source_metadata_sha256",
                )
                if metadata.get(key)
            }
