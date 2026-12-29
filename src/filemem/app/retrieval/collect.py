"""Bounded deterministic evidence sets over the catalog and event map."""

import json
import os
import re
import time
from pathlib import Path
from pathlib import PurePosixPath
from filemem.errors import FileMemError
from filemem.knowledge.analysis.grouped_sets import directory_of, directory_overview, extension_variant_hint
from filemem.core.security import no_links
from filemem.app.limits import (
    MAX_AGGREGATE_ROWS,
    MAX_EVIDENCE_SETS,
)
from filemem.app.support import digest
from filemem.app.derived.calendar_events import iso_to_ns


class CollectUseCases:
    """Bounded deterministic evidence sets over the catalog and event map."""

    def collect(
        self,
        source_id: str | None = None,
        extension: str | None = None,
        status: str | None = None,
        level: int | None = None,
        event_kind: str | None = None,
        modified_after: str | None = None,
        modified_before: str | None = None,
        text: str | None = None,
        text_match: str | None = None,
        path_prefix: str | None = None,
        path_exact: str | None = None,
        reduce: str | None = None,
        offset: int = 0,
        limit: int = 50,
        expect_generation: int | None = None,
        persist: bool = False,
        set_id: str | None = None,
        owner_only: bool = False,
        directory_depth: int | None = None,
        directory_groups: int = 40,
    ):
        """Bounded deterministic evidence set over live-valid metadata rows.

        Bounded membership over the local catalog and event map with an
        explicit collection boundary. ``count`` is exact only when ``exhaustive``
        is true; otherwise it is ``None`` with ``at_least`` as a lower bound.
        Never a global total or proof of absence. ``path_prefix`` scopes a set
        to a live permitted source-relative directory; ``path_exact`` selects
        one live permitted source-relative file. ``text`` matches indexed
        extracted text using any term by default or every term at file scope
        when ``text_match="all"``; ``reduce`` computes a bounded numeric reduction over
        ``size_bytes``. With ``persist=True`` the set is stored durably; a later
        call with ``set_id`` reloads the stored spec and re-derives membership.
        ``owner_only`` applies a configured identity-owner entity guard and is
        persisted in the set specification for deterministic replay.
        """
        loaded_set = False
        stored_owner = None
        if set_id is not None:
            if (
                not isinstance(set_id, str)
                or not set_id
                or len(set_id) > 128
                or not re.fullmatch(r"[0-9a-f]+", set_id)
            ):
                raise FileMemError(
                    "Collect set_id must be a hexadecimal set identifier.",
                    "invalid_input",
                    2,
                )
            if any(
                value is not None
                for value in (
                    extension,
                    status,
                    level,
                    event_kind,
                    modified_after,
                    modified_before,
                    text,
                    text_match,
                    path_prefix,
                    path_exact,
                    reduce,
                    expect_generation,
                    owner_only if owner_only else None,
                )
            ):
                raise FileMemError(
                    "Provide a set_id alone, or filters, not both.", "invalid_input", 2
                )
            with self.lock:
                row = self.store.db.execute(
                    "SELECT * FROM evidence_sets WHERE id=?", (set_id,)
                ).fetchone()
                if row is None:
                    raise FileMemError("Evidence set not found.", "invalid_input", 2)
                if source_id is not None and source_id != row["source_id"]:
                    raise FileMemError(
                        "Evidence set belongs to a different scope.",
                        "permission_denied",
                        4,
                    )
                spec = json.loads(row["spec"])
                if row["generation"] != self.store.revision() and not (
                    # Same-byte representation writes cannot change which
                    # catalog paths a path/extension/directory set contains;
                    # membership is re-derived live below. Content, status,
                    # level, event and owner-scoped sets stay strictly stale.
                    row["generation"] >= self.store.catalog_revision()
                    and all(
                        spec.get(key) in (None, False)
                        for key in (
                            "status", "level", "event_kind", "text", "text_match",
                            "reduce", "owner_only",
                        )
                    )
                ):
                    raise FileMemError(
                        "Evidence set changed; collect again.", "stale_set", 4
                    )
            source_id = spec.get("source_id")
            extension = spec.get("extension")
            status = spec.get("status")
            level = spec.get("level")
            event_kind = spec.get("event_kind")
            modified_after = spec.get("modified_after")
            modified_before = spec.get("modified_before")
            text = spec.get("text")
            text_match = spec.get("text_match")
            path_prefix = spec.get("path_prefix")
            path_exact = spec.get("path_exact")
            reduce = spec.get("reduce")
            owner_only = bool(spec.get("owner_only", False))
            stored_owner = spec.get("owner_value")
            loaded_set = True
        if type(persist) is not bool:
            raise FileMemError("Collect persist must be true or false.", "invalid_input", 2)
        if type(owner_only) is not bool:
            raise FileMemError("Collect owner_only must be true or false.", "invalid_input", 2)
        owner_only = owner_only and self._entity_guard_enabled()
        owner_key = (
            stored_owner
            if owner_only and isinstance(stored_owner, str)
            else (self.store.settings().get("identity.owner") or "")
        ).strip().lower()
        if owner_only and not owner_key:
            raise FileMemError(
                "Configure identity.owner before using the owner_only entity guard.",
                "invalid_input",
                2,
            )
        if type(limit) is not int or not 1 <= limit <= 200:
            raise FileMemError("Collect limit must be 1–200.", "invalid_input", 2)
        if type(offset) is not int or not 0 <= offset <= 10000:
            raise FileMemError("Collect offset must be 0–10000.", "invalid_input", 2)
        for name, value in (
            ("extension", extension),
            ("status", status),
            ("event_kind", event_kind),
        ):
            if value is not None and (
                not isinstance(value, str) or not value or len(value) > 40
            ):
                raise FileMemError(
                    f"Collect {name} must be a short string.", "invalid_input", 2
                )
        if extension is not None:
            extension = extension.casefold().lstrip(".")
        if level is not None and (type(level) is not int or not 0 <= level <= 9):
            raise FileMemError(
                "Collect level must be a small non-negative integer.",
                "invalid_input",
                2,
            )
        after_ns = before_ns = None
        if modified_after is not None:
            after_ns = iso_to_ns(modified_after)
            if after_ns is None:
                raise FileMemError(
                    "Collect modified_after must be an ISO-8601 timestamp.",
                    "invalid_input",
                    2,
                )
        if modified_before is not None:
            before_ns = iso_to_ns(modified_before)
            if before_ns is None:
                raise FileMemError(
                    "Collect modified_before must be an ISO-8601 timestamp.",
                    "invalid_input",
                    2,
                )
        if text is not None and (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > 200
            or "\x00" in text
            or "\n" in text
            or "\r" in text
        ):
            raise FileMemError(
                "Collect text must be a short single-line string.", "invalid_input", 2
            )
        if text is not None and event_kind is not None:
            raise FileMemError(
                "Collect text applies to file sets, not event sets.",
                "invalid_input",
                2,
            )
        if text_match is not None and text_match not in {"any", "all"}:
            raise FileMemError(
                "Collect text_match must be 'any' or 'all'.", "invalid_input", 2
            )
        if text_match is not None and text is None:
            raise FileMemError(
                "Collect text_match requires a text filter.", "invalid_input", 2
            )
        prefix_root = None
        if path_exact is not None:
            if (
                not isinstance(path_exact, str)
                or not path_exact.strip()
                or len(path_exact) > 1000
                or "\\" in path_exact
                or "\x00" in path_exact
                or not source_id
                or event_kind is not None
                or path_prefix is not None
            ):
                raise FileMemError(
                    "Collect path_exact must be one normalized source-relative file path, "
                    "with source_id and without path_prefix or event_kind.",
                    "invalid_input",
                    2,
                )
            exact_relative = PurePosixPath(path_exact)
            if (
                exact_relative.is_absolute()
                or exact_relative.as_posix() != path_exact
                or any(part in {"", ".", ".."} for part in path_exact.split("/"))
            ):
                raise FileMemError(
                    "Collect path_exact must be normalized and contain no dot segments.",
                    "invalid_input",
                    2,
                )
            source = self._source(source_id)
            exact_candidate = Path(source["root"]).joinpath(*exact_relative.parts)
            if (
                not no_links(exact_candidate)
                or not self._allowed(exact_candidate, source)
            ):
                raise FileMemError(
                    "Collect path_exact must resolve within this permitted source without symlink components.",
                    "permission_denied",
                    4,
                )
            if not exact_candidate.is_file() or not os.access(
                exact_candidate, os.R_OK, effective_ids=True
            ):
                raise FileMemError(
                    "Collect path_exact file was not found or is unreadable within this source; "
                    "copy an exact path from a current candidate result.",
                    "invalid_tool",
                    2,
                )
            with self.lock:
                catalog_entry = self.store.db.execute(
                    "SELECT 1 FROM file_catalog WHERE source_id=? AND path=?",
                    (source_id, str(exact_candidate)),
                ).fetchone()
            if catalog_entry is None:
                raise FileMemError(
                    "Collect path_exact file is not in the current catalog; index this source before projecting it.",
                    "not_indexed",
                    1,
                )
            if path_prefix is not None:
                raise FileMemError(
                    "Collect path_exact cannot be combined with path_prefix.",
                    "invalid_input",
                    2,
                )
        if path_prefix is not None:
            if (
                not isinstance(path_prefix, str)
                or not path_prefix.strip()
                or len(path_prefix) > 1000
                or "\\" in path_prefix
                or "\x00" in path_prefix
            ):
                raise FileMemError(
                    "Collect path_prefix must be a source-relative directory path.",
                    "invalid_input",
                    2,
                )
            prefix = PurePosixPath(path_prefix)
            if (
                prefix.is_absolute()
                or any(part in {".", ".."} for part in path_prefix.split("/"))
                or any(part == "" for part in path_prefix.split("/")[:-1])
            ):
                raise FileMemError(
                    "Collect path_prefix must be normalized and contain no dot segments.",
                    "invalid_input",
                    2,
                )
            if not source_id:
                raise FileMemError(
                    "Collect path_prefix requires an explicit source_id.",
                    "invalid_input",
                    2,
                )
            source = self._source(source_id)
            # Small models often render a directory with underscores where the
            # indexed path uses spaces, or include a harmless trailing slash.
            # Resolve only a unique component match beneath the registered
            # source, and persist the resulting exact path. Never accept dot
            # segments or follow a symlink while resolving the alias.
            prefix_root = Path(source["root"])
            resolved_parts = []
            for part in prefix.parts:
                candidate = prefix_root / part
                if candidate.is_dir() and not candidate.is_symlink():
                    resolved = part
                else:
                    normalize = lambda value: re.sub(r"[^a-z0-9]+", "", value.casefold())
                    key = normalize(part)
                    matches = []
                    if prefix_root.is_dir() and not prefix_root.is_symlink():
                        try:
                            matches = [
                                child.name for child in prefix_root.iterdir()
                                if child.is_dir() and not child.is_symlink()
                                and normalize(child.name) == key
                            ]
                        except OSError:
                            matches = []
                    if len(matches) != 1:
                        raise FileMemError(
                            "Collect path_prefix directory was not found under this source; "
                            "use an exact source-relative directory path.",
                            "invalid_tool",
                            2,
                        )
                    resolved = matches[0]
                resolved_parts.append(resolved)
                prefix_root = prefix_root / resolved
            path_prefix = PurePosixPath(*resolved_parts).as_posix()
            if not prefix_root.is_dir():
                raise FileMemError(
                    "Collect path_prefix directory was not found under this source; "
                    "use an exact source-relative directory path.",
                    "invalid_tool",
                    2,
                )
            if not no_links(prefix_root) or not self._allowed(prefix_root, source):
                raise FileMemError(
                    "Collect path_prefix must resolve to an existing permitted directory without symlink components.",
                    "permission_denied",
                    4,
                )
        if reduce is not None and reduce not in ("sum", "mean", "min", "max"):
            raise FileMemError(
                "Collect reduce must be sum, mean, min or max.", "invalid_input", 2
            )
        if reduce is not None and event_kind is not None:
            raise FileMemError(
                "Numeric reductions apply to file sets only.", "invalid_input", 2
            )
        matched_paths = None
        match = None
        if text is not None:
            words = list(dict.fromkeys(re.findall(r"\w+", text, re.UNICODE)))[:32]
            match = (
                " OR ".join('"' + word.replace('"', '""') + '"' for word in words)
                if words
                else None
            )
            text_match = (text_match or "any") if text is not None else None
        spec = {"source_id": source_id, "extension": extension, "status": status, "level": level, "event_kind": event_kind, "modified_after": modified_after, "modified_before": modified_before, "text": text, "text_match": text_match, "path_prefix": path_prefix, "path_exact": path_exact, "reduce": reduce, "owner_only": owner_only, "owner_value": owner_key if owner_only else None}
        with self.lock:
            metadata_validated = {}
            generation = self.store.revision()
            if expect_generation is not None and expect_generation != generation:
                raise FileMemError(
                    "Evidence set changed; collect again.", "stale_set", 4
                )
            selected = [self._source(source_id)] if source_id else self.sources()
            if text is not None:
                if match is None:
                    matched_paths = set()
                else:
                    if text_match == "all" and len(words) > 1:
                        term_paths = []
                        for word in words:
                            rows = self.store.db.execute(
                                "SELECT DISTINCT d.path FROM chunk_fts "
                                "JOIN chunks c ON c.id=chunk_fts.id "
                                "JOIN documents d ON d.id=c.document_id "
                                "JOIN sources s ON s.id=d.source_id "
                                "WHERE chunk_fts MATCH ? AND s.active=1",
                                ('"' + word.replace('"', '""') + '"',),
                            ).fetchall()
                            term_paths.append({row["path"] for row in rows})
                        matched_paths = set.intersection(*term_paths) if term_paths else set()
                    else:
                        rows = self.store.db.execute(
                            "SELECT DISTINCT d.path FROM chunk_fts "
                            "JOIN chunks c ON c.id=chunk_fts.id "
                            "JOIN documents d ON d.id=c.document_id "
                            "JOIN sources s ON s.id=d.source_id "
                            "WHERE chunk_fts MATCH ? AND s.active=1",
                            (match,),
                        ).fetchall()
                        matched_paths = {row["path"] for row in rows}
            matched: list = []
            ext_seen: dict = {}
            considered = unavailable = 0
            exhausted = False
            text_coverage_counts = {
                "scope_rows": 0,
                "indexed_body_rows": 0,
                "metadata_only_rows": 0,
                "partial_rows": 0,
                "failed_rows": 0,
                "unknown_rows": 0,
            }
            for source in selected:
                if event_kind is not None:
                    rows = self.store.db.execute(
                        "SELECT path, kind, t_start_ns, locator FROM events "
                        "WHERE source_id=?",
                        (source["id"],),
                    ).fetchall()
                else:
                    if path_exact is not None:
                        exact_path = str(Path(source["root"]) / PurePosixPath(path_exact))
                        rows = self.store.db.execute(
                            "SELECT path, metadata, status FROM file_catalog "
                            "WHERE source_id=? AND path=?",
                            (source["id"], exact_path),
                        ).fetchall()
                    elif prefix_root is not None:
                        escaped_prefix = str(prefix_root).rstrip(os.sep)
                        for character in ("\\", "%", "_"):
                            escaped_prefix = escaped_prefix.replace(character, "\\" + character)
                        rows = self.store.db.execute(
                            "SELECT path, metadata, status FROM file_catalog "
                            "WHERE source_id=? AND path LIKE ? ESCAPE '\\'",
                            (source["id"], escaped_prefix + os.sep + "%"),
                        ).fetchall()
                    else:
                        rows = self.store.db.execute(
                            "SELECT path, metadata, status FROM file_catalog "
                            "WHERE source_id=?",
                            (source["id"],),
                        ).fetchall()
                for row in rows:
                    if considered >= MAX_AGGREGATE_ROWS:
                        exhausted = True
                        break
                    considered += 1
                    path = Path(row["path"])
                    if not self._allowed(path, source) or not os.access(
                        path, os.R_OK, effective_ids=True
                    ) or not self._path_metadata_current(source["id"], path, validated=metadata_validated):
                        unavailable += 1
                        continue
                    if owner_only:
                        if not self._entity_source_current(source, path, metadata_validated):
                            unavailable += 1
                            continue
                        owner_match = self.store.db.execute(
                            "SELECT 1 FROM entities WHERE source_id=? AND path=? AND value=? LIMIT 1",
                            (source["id"], str(path), owner_key),
                        ).fetchone()
                        if owner_match is None:
                            continue
                    if event_kind is not None:
                        if row["kind"] != event_kind:
                            continue
                        stamp = row["t_start_ns"]
                        if after_ns is not None and (stamp is None or stamp < after_ns):
                            continue
                        if before_ns is not None and (stamp is None or stamp > before_ns):
                            continue
                        matched.append(
                            {
                                "source_id": source["id"],
                                "path": path.relative_to(
                                    Path(source["root"])
                                ).as_posix(),
                                "kind": row["kind"],
                                "locator": row["locator"],
                            }
                        )
                        continue
                    metadata = json.loads(row["metadata"])
                    if extension is not None:
                        seen_extension = (metadata.get("extension") or "(none)").casefold().lstrip(".")
                        ext_seen[seen_extension] = ext_seen.get(seen_extension, 0) + 1
                        if seen_extension != extension:
                            continue
                    if status is not None and row["status"] != status:
                        continue
                    if level is not None and metadata.get("level") != level:
                        continue
                    stamp = metadata.get("mtime_ns")
                    if after_ns is not None and (stamp is None or stamp < after_ns):
                        continue
                    if before_ns is not None and (stamp is None or stamp > before_ns):
                        continue
                    if text is not None:
                        text_coverage_counts["scope_rows"] += 1
                        indexed_level = metadata.get("level")
                        if (
                            row["status"] == "ready"
                            and type(indexed_level) is int
                            and indexed_level >= 2
                        ):
                            text_coverage_counts["indexed_body_rows"] += 1
                        elif row["status"] == "metadata":
                            text_coverage_counts["metadata_only_rows"] += 1
                        elif row["status"] == "partial":
                            text_coverage_counts["partial_rows"] += 1
                        elif row["status"] == "failed":
                            text_coverage_counts["failed_rows"] += 1
                        elif indexed_level == 1:
                            text_coverage_counts["metadata_only_rows"] += 1
                        else:
                            text_coverage_counts["unknown_rows"] += 1
                    if matched_paths is not None and str(path) not in matched_paths:
                        continue
                    matched.append(
                        {
                            "source_id": source["id"],
                            "path": path.relative_to(Path(source["root"])).as_posix(),
                            "kind": "file",
                            "locator": None,
                            "directory": directory_of(path.relative_to(Path(source["root"])).as_posix()),
                            "extension": metadata.get("extension"),
                            "status": row["status"],
                            "level": metadata.get("level"),
                            "modified_ns": metadata.get("mtime_ns"),
                            "source_created_at": metadata.get("source_created_at"),
                            "source_modified_at": metadata.get("source_modified_at"),
                            "source_metadata_source": metadata.get("source_metadata_workbook"),
                            "size_bytes": metadata.get("size_bytes"),
                            "duration_seconds": metadata.get("duration_seconds"),
                            **self._image_catalog_projection(metadata),
                        }
                    )
                if exhausted:
                    break
            matched.sort(
                key=lambda item: (
                    item["source_id"],
                    item["path"],
                    item["kind"],
                    item["locator"] or "",
                )
            )
            exhaustive = not exhausted and unavailable == 0
            observed = len(matched)
            text_coverage = None
            if text is not None:
                unindexed_rows = sum(
                    text_coverage_counts[key]
                    for key in (
                        "metadata_only_rows", "partial_rows", "failed_rows", "unknown_rows"
                    )
                )
                text_complete = exhaustive and unindexed_rows == 0
                text_coverage = {
                    **text_coverage_counts,
                    "unavailable_rows": unavailable,
                    "scan_exhaustive": exhaustive,
                    "status": "complete" if text_complete else "partial",
                    "scope": "catalog files after non-text filters, before text membership",
                    "coverage": (
                        "Complete for the indexed file-body boundary only."
                        if text_complete
                        else (
                            "Partial text-index coverage: the lexical predicate matches only "
                            "currently indexed chunks, including OS metadata; files without "
                            "indexed body text may also match and were not searched."
                        )
                    ),
                }
            boundary = {
                "scanned_rows": considered,
                "readable_rows": max(0, considered - unavailable),
                "matched_rows": observed,
                "excluded_rows": max(0, considered - unavailable - observed),
                "unavailable_rows": unavailable,
                "exhaustive": exhaustive,
                "scope": "active permitted local index at generation",
            }
            neighbor_checks = []
            if event_kind is None and matched:
                anchors = []
                for member in matched:
                    key = (member["source_id"], str(Path(member["path"]).parent))
                    if key not in anchors and len(anchors) < 8:
                        anchors.append(key)
                matched_keys = {(member["source_id"], member["path"]) for member in matched}
                for anchor_source, relative_parent in anchors:
                    anchor = self._source(anchor_source)
                    parent = Path(anchor["root"]) / relative_parent
                    indexed = readable = selected = 0
                    for candidate in self.store.db.execute(
                        "SELECT path FROM file_catalog WHERE source_id=?",
                        (anchor_source,),
                    ):
                        candidate_path = Path(candidate["path"])
                        if candidate_path.parent != parent:
                            continue
                        indexed += 1
                        if not self._allowed(candidate_path, anchor) or not os.access(
                            candidate_path, os.R_OK, effective_ids=True
                        ):
                            continue
                        readable += 1
                        relative = candidate_path.relative_to(Path(anchor["root"])).as_posix()
                        if (anchor_source, relative) in matched_keys:
                            selected += 1
                    neighbor_checks.append(
                        {
                            "directory": relative_parent or ".",
                            "indexed_rows": indexed,
                            "readable_rows": readable,
                            "matched_rows": selected,
                            "unselected_rows": max(0, readable - selected),
                            "complete": unavailable == 0,
                        }
                    )
            boundary["neighbor_checks"] = neighbor_checks
            page = matched[offset : offset + limit]
            next_offset = offset + limit if offset + limit < observed else None
            reasons = []
            if exhausted:
                reasons.append("scan_limit")
            if unavailable:
                reasons.append("unavailable")
            set_id = digest(json.dumps(spec, sort_keys=True))
            reduction = None
            if reduce is not None:
                numbers = [
                    member["size_bytes"]
                    for member in matched
                    if isinstance(member.get("size_bytes"), int)
                ]
                if reduce == "sum":
                    computed = sum(numbers)
                elif not numbers:
                    computed = None
                elif reduce == "mean":
                    computed = sum(numbers) / len(numbers)
                elif reduce == "min":
                    computed = min(numbers)
                else:
                    computed = max(numbers)
                reduction = {
                    "field": "size_bytes",
                    "operation": reduce,
                    "value": computed if exhaustive else None,
                    "partial_value": None if exhaustive else computed,
                    "sample": len(numbers),
                    "set_id": set_id,
                    "generation": generation,
                    "operands": [
                        {
                            "source_id": member["source_id"],
                            "path": member["path"],
                            "value": member["size_bytes"],
                        }
                        for member in matched[:256]
                        if isinstance(member.get("size_bytes"), int)
                    ],
                }
            coverage = (
                "Deterministic metadata set over live-valid permitted rows in the "
                "local index only; count is exact only when exhaustive is true, "
                "otherwise it is a lower bound. Denied, stale or unreadable rows "
                "are excluded and reported as unavailable; this is not proof of a "
                "global total or absence."
            )
            if text is not None:
                coverage += (
                    " Text membership matches indexed chunks only, including "
                    "OS-metadata text. `text_coverage` separately reports whether "
                    "the catalog files in scope have indexed body text; an exhaustive "
                    "catalog scan is not by itself a complete text search."
                )
            if path_prefix is not None:
                coverage += (
                    " Path membership is scoped to descendants of live permitted "
                    f"source-relative directory {path_prefix!r}."
                )
            if owner_only:
                coverage += (
                    " owner_only matched configured identity.owner mentions in the "
                    "deterministic entity registry; this is not proof of identity."
                )
            persisted = False
            if persist:
                with self.store.db:
                    self.store.db.execute(
                        "INSERT OR REPLACE INTO evidence_sets VALUES(?,?,?,?,?,?,?,?)",
                        (
                            set_id,
                            json.dumps(spec, sort_keys=True),
                            generation,
                            source_id,
                            observed,
                            1 if exhaustive else 0,
                            coverage,
                            time.time(),
                        ),
                    )
                    self.store.db.execute(
                        "DELETE FROM evidence_sets WHERE id NOT IN "
                        "(SELECT id FROM evidence_sets ORDER BY created_at DESC LIMIT ?)",
                        (MAX_EVIDENCE_SETS,),
                    )
                persisted = True
            overview = extra = None
            if directory_depth is not None and event_kind is None:
                overview = directory_overview(matched, directory_depth, directory_groups)
            hint = extension_variant_hint(extension, ext_seen) if extension and not observed else None
            extra = {}
            if overview is not None:
                extra["directory_overview"] = overview
            if hint is not None:
                extra["extension_variant_hint"] = hint
            return {
                **extra,
                "set_id": set_id,
                "generation": generation,
                "spec": spec,
                "members": page,
                "offset": offset,
                "limit": limit,
                "next_offset": next_offset,
                "observed": observed,
                "exhaustive": exhaustive,
                "at_least": observed if not exhaustive else None,
                "count": observed if exhaustive else None,
                "reduction": reduction,
                "truncated": next_offset is not None,
                "truncation_reasons": reasons,
                "unavailable": unavailable,
                "coverage": coverage,
                "text_coverage": text_coverage,
                "persisted": persisted,
                "verified": loaded_set,
                "boundary": boundary,
            }
