"""Catalog search and candidate-file listings."""

import hashlib
import calendar
import json
import math
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath
from filemem.errors import FileMemError
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES
from filemem.app.derived.calendar_events import timestamp


class CandidateUseCases:
    """Catalog search and candidate-file listings."""

    def search_catalog(
        self,
        query: str,
        source_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ):
        """Search only indexed metadata; never searches extracted content."""
        if not isinstance(query, str) or not query.strip() or len(query) > 200:
            raise FileMemError("Catalog query must be a short non-empty string.", "invalid_input", 2)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise FileMemError("Catalog search limit must be 1–100.", "invalid_input", 2)
        if type(offset) is not int or not 0 <= offset <= 10000:
            raise FileMemError("Catalog search offset must be 0–10000.", "invalid_input", 2)
        term = query.casefold().strip()
        with self.lock:
            metadata_validated = {}
            selected = [self._source(source_id)] if source_id else self.sources()
            # Collect before paging so file/event interleaving is stable across
            # SQLite scan order and repeated calls. Keep the metadata route
            # bounded even when a broad query matches a very large catalog.
            candidates = []
            max_candidates = 20_000
            unavailable = 0
            scan_truncated = False
            for source in selected:
                rows = self.store.db.execute(
                    """
                    SELECT f.id AS catalog_id, f.path, f.metadata, f.status,
                           d.id AS document_id, d.version AS document_version
                    FROM file_catalog f
                    LEFT JOIN documents d ON d.source_id=f.source_id AND d.path=f.path
                    WHERE f.source_id=?
                    """,
                    (source["id"],),
                )
                for row in rows:
                    path = Path(row["path"])
                    metadata = json.loads(row["metadata"])
                    relative = path.relative_to(Path(source["root"])).as_posix()
                    metadata_fields = {
                        "path": relative,
                        "extension": metadata.get("extension"),
                        "status": row["status"],
                        "level": metadata.get("level"),
                        "size_bytes": metadata.get("size_bytes"),
                        "modified_ns": metadata.get("mtime_ns"),
                        "duration_seconds": metadata.get("duration_seconds"),
                    }
                    matched_fields = [
                        name for name, value in metadata_fields.items()
                        if term in str(value or "").casefold()
                    ]
                    if not matched_fields:
                        continue
                    # Match stored metadata first; live access/currency checks
                    # run only for rows that can be returned (they were O(catalog)
                    # secure stats per search, ~35 s on a network filesystem).
                    if not self._allowed(path, source) or not os.access(
                        path, os.R_OK, effective_ids=True
                    ) or not self._path_metadata_current(source["id"], path, validated=metadata_validated):
                        unavailable += 1
                        continue
                    if len(candidates) >= max_candidates:
                        scan_truncated = True
                        break
                    candidates.append(
                        {
                            "catalog_id": row["catalog_id"],
                            "source_id": source["id"],
                            "path": relative,
                            "document_id": row["document_id"],
                            "document_version": row["document_version"],
                            "kind": "file",
                            "extension": metadata.get("extension"),
                            "status": row["status"],
                            "level": metadata.get("level"),
                            "size_bytes": metadata.get("size_bytes"),
                            "modified_ns": metadata.get("mtime_ns"),
                            "duration_seconds": metadata.get("duration_seconds"),
                            "matched_fields": matched_fields,
                        }
                    )
                if scan_truncated:
                    break
                event_rows = self.store.db.execute(
                    "SELECT path, kind, summary, t_start_ns, t_end_ns, locator "
                    "FROM events WHERE source_id=?",
                    (source["id"],),
                )
                for row in event_rows:
                    if row["kind"] == "modified":
                        # File modification rows duplicate file_catalog metadata;
                        # calendar/derived event rows remain searchable here.
                        continue
                    path = Path(row["path"])
                    relative = path.relative_to(Path(source["root"])).as_posix()
                    event_fields = {
                        "path": relative,
                        "kind": row["kind"],
                        "summary": row["summary"],
                        "locator": row["locator"],
                        "start": timestamp(row["t_start_ns"]),
                        "end": timestamp(row["t_end_ns"]),
                    }
                    matched_fields = [
                        name for name, value in event_fields.items()
                        if term in str(value or "").casefold()
                    ]
                    if not matched_fields:
                        continue
                    if not self._allowed(path, source) or not os.access(
                        path, os.R_OK, effective_ids=True
                    ) or not self._path_metadata_current(source["id"], path, validated=metadata_validated):
                        unavailable += 1
                        continue
                    if len(candidates) >= max_candidates:
                        scan_truncated = True
                        break
                    candidates.append(
                        {
                            "source_id": source["id"],
                            "path": relative,
                            "kind": row["kind"],
                            "summary": row["summary"],
                            "start": timestamp(row["t_start_ns"]),
                            "end": timestamp(row["t_end_ns"]),
                            "locator": row["locator"],
                            "matched_fields": matched_fields,
                        }
                    )
                if scan_truncated:
                    break
            candidates.sort(
                key=lambda item: (
                    item["source_id"],
                    item["path"],
                    item["kind"],
                    str(item.get("start") or ""),
                    str(item.get("end") or ""),
                    str(item.get("locator") or ""),
                    str(item.get("summary") or ""),
                )
            )
            matched_count = len(candidates)
            items = candidates[offset : offset + limit]
            truncated = scan_truncated or offset + len(items) < matched_count
            return {
                "items": items,
                "query": query,
                "offset": offset,
                "limit": limit,
                "observed": matched_count,
                "next_offset": offset + limit if truncated else None,
                "truncated": truncated,
                "unavailable": unavailable,
                "coverage": "Metadata-only catalog search over live-valid permitted indexed files and events; it does not search extracted content and an empty result is not proof of absence. `unavailable` counts matching rows that failed live checks.",
            }

    def list_candidate_files(
        self, candidate_type: str, source_id: str | None = None,
        limit: int = 8, offset: int = 0, query: str | None = None,
    ):
        """Page through live-valid media or visual-document catalog paths.

        The result is a metadata-only navigation aid. It never reads content,
        creates a citation for content claims, or asserts that omitted media
        lacks relevant information.
        """
        suffixes = {
            "image": IMAGE_SUFFIXES,
            "audio": AUDIO_SUFFIXES,
            "video": VIDEO_SUFFIXES,
            "document": frozenset({".pdf", ".docx", ".pptx", ".xlsx"}),
        }
        if not isinstance(candidate_type, str) or candidate_type not in suffixes:
            raise FileMemError(
                "Candidate type must be image, audio, video or document.",
                "invalid_input", 2,
            )
        if type(limit) is not int or not 1 <= limit <= 20:
            raise FileMemError("Media candidate limit must be 1–20.", "invalid_input", 2)
        if type(offset) is not int or not 0 <= offset <= 20000:
            raise FileMemError("Media candidate offset must be 0–20000.", "invalid_input", 2)
        if query is not None and (
            not isinstance(query, str) or len(query) > 4000 or "\x00" in query
        ):
            raise FileMemError("Candidate query must be at most 4000 characters.", "invalid_input", 2)
        with self.lock:
            metadata_validated = {}
            selected = [self._source(source_id)] if source_id else self.sources()
            candidates = []
            unavailable = 0
            scan_truncated = False
            scanned = 0
            max_scanned = 20000
            for source in selected:
                remaining = max_scanned - scanned
                if remaining <= 0:
                    scan_truncated = True
                    break
                rows = self.store.db.execute(
                    "SELECT id, path, metadata, status FROM file_catalog "
                    "WHERE source_id=? ORDER BY path LIMIT ?",
                    (source["id"], remaining + 1),
                )
                for row in rows:
                    if scanned >= max_scanned:
                        scan_truncated = True
                        break
                    scanned += 1
                    path = Path(row["path"])
                    if path.suffix.lower() not in suffixes[candidate_type]:
                        continue
                    if not self._allowed(path, source) or not os.access(
                        path, os.R_OK, effective_ids=True
                    ) or not self._path_metadata_current(source["id"], path, validated=metadata_validated):
                        unavailable += 1
                        continue
                    metadata = json.loads(row["metadata"])
                    candidates.append({
                        "catalog_id": row["id"],
                        "source_id": source["id"],
                        "path": path.relative_to(Path(source["root"])).as_posix(),
                        "extension": metadata.get("extension"),
                        "status": row["status"],
                        "level": metadata.get("level"),
                        "duration_seconds": metadata.get("duration_seconds"),
                        "source_created_at": metadata.get("source_created_at"),
                        "source_modified_at": metadata.get("source_modified_at"),
                    })
                if scan_truncated:
                    break
            candidates.sort(key=lambda item: (item["source_id"], item["path"].casefold(), item["path"]))
            common_name_tokens = {
                "new", "test", "tests", "validation", "valid", "train", "training",
                "sample", "copy", "final", "draft", "temp", "tmp", "video",
                "image", "audio", "clip", "recording", "record", "file", "media",
                "part", "segment",
            }
            token_frequency = {}
            for item in candidates:
                stem = PurePosixPath(item["path"]).stem.casefold()
                for token in set(re.findall(r"[a-z0-9]+", stem)):
                    token_frequency[token] = token_frequency.get(token, 0) + 1

            def filename_specificity(item):
                stem = PurePosixPath(item["path"]).stem.casefold()
                tokens = {
                    token for token in re.findall(r"[a-z0-9]+", stem)
                    if len(token) >= 4 and token not in common_name_tokens
                }
                return sum(
                    math.log((len(candidates) + 1) / (token_frequency.get(token, 0) + 1))
                    for token in tokens
                )

            # Avoid making the first metadata page an arbitrary wall of files
            # from one large folder.  Round-robin top-level directories keeps
            # page offsets deterministic while exposing more of the source's
            # media structure to a bounded discovery turn.
            by_directory = {}
            for item in candidates:
                parts = PurePosixPath(item["path"]).parts
                directory = parts[0] if len(parts) > 1 else ""
                by_directory.setdefault((item["source_id"], directory), []).append(item)
            for members in by_directory.values():
                members.sort(key=lambda item: (
                    -filename_specificity(item),
                    item["path"].casefold(), item["path"],
                ))
            candidates = []
            directory_keys = sorted(by_directory)
            while any(by_directory.values()):
                for key in directory_keys:
                    if by_directory[key]:
                        candidates.append(by_directory[key].pop(0))
            query_dates = self._candidate_query_dates(query or "")
            ranking = "source_catalog_order"
            ranking_dates = ()
            if query_dates:
                def source_date_distance(item):
                    raw = item.get("source_created_at") or item.get("source_modified_at")
                    if not isinstance(raw, str):
                        return None
                    try:
                        value = datetime.fromisoformat(
                            raw[:-1] + "+00:00" if raw.endswith("Z") else raw
                        )
                    except ValueError:
                        return None
                    if value.tzinfo is None:
                        value = value.replace(tzinfo=timezone.utc)
                    return min(
                        abs((value.date() - candidate_date).days)
                        for candidate_date in query_dates
                    )

                distances = {
                    (item["source_id"], item["path"]): source_date_distance(item)
                    for item in candidates
                }
                if any(value is not None for value in distances.values()):
                    candidates.sort(key=lambda item: (
                        distances[(item["source_id"], item["path"])] is None,
                        distances[(item["source_id"], item["path"])]
                        if distances[(item["source_id"], item["path"])] is not None
                        else math.inf,
                        -filename_specificity(item),
                        item["source_id"], item["path"].casefold(), item["path"],
                    ))
                    ranking = "source_timestamp_proximity"
                    ranking_dates = tuple(value.isoformat() for value in query_dates)
            observed = len(candidates)
            items = candidates[offset : offset + limit]
            page_has_more = offset + len(items) < observed
            complete = not scan_truncated and unavailable == 0
            result = {
                "candidate_type": candidate_type,
                "ranking": ranking,
                "ranking_dates": ranking_dates,
                "items": items,
                "offset": offset,
                "limit": limit,
                "observed": observed,
                "next_offset": offset + len(items) if page_has_more else None,
                "truncated": scan_truncated or page_has_more,
                "complete": complete,
                "unavailable": unavailable,
                "coverage": (
                    f"Metadata-only {candidate_type} catalog over registered sources; "
                    f"{observed} live-readable candidates observed. No candidate content "
                    "was inspected; candidates cannot support content claims. "
                    + ("The scan reached its 20,000-file bound. " if scan_truncated else "")
                    + (f"{unavailable} catalog paths were unavailable. " if unavailable else "")
                    + ("More observed candidates remain on the next page." if page_has_more else "")
                ),
            }
            # Preserve the existing media result key while sharing one bounded
            # implementation for document navigation.
            if candidate_type != "document":
                result["media_type"] = candidate_type
            return result

    @staticmethod
    def _candidate_query_dates(query: str) -> tuple[date, ...]:
        """Extract explicit calendar dates for R0 metadata candidate ordering."""
        if not query:
            return ()
        found: set[date] = set()
        for year, month, day in re.findall(
            r"\b(19\d{2}|20\d{2})-(\d{1,2})-(\d{1,2})\b", query,
        ):
            try:
                found.add(datetime(int(year), int(month), int(day)).date())
            except ValueError:
                continue
        month_numbers = {
            name.casefold(): index
            for index, name in enumerate(calendar.month_name) if name
        }
        month_numbers.update({
            name.casefold(): index
            for index, name in enumerate(calendar.month_abbr) if name
        })
        month_pattern = "|".join(sorted(month_numbers, key=len, reverse=True))
        patterns = (
            rf"\b({month_pattern})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?[,]?\s+((?:19|20)\d{{2}})\b",
            rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pattern})\.?[,]?\s+((?:19|20)\d{{2}})\b",
        )
        for pattern_index, pattern in enumerate(patterns):
            for first, second, year in re.findall(pattern, query, flags=re.IGNORECASE):
                month_name, day = (first, second) if pattern_index == 0 else (second, first)
                month_number = month_numbers.get(month_name.casefold().rstrip("."))
                if month_number is None:
                    continue
                try:
                    found.add(datetime(int(year), month_number, int(day)).date())
                except ValueError:
                    continue
        return tuple(sorted(found))

    def list_media_candidates(
        self, media_type: str, source_id: str | None = None,
        limit: int = 8, offset: int = 0, query: str | None = None,
    ):
        """Compatibility wrapper for the existing media-candidate API."""
        if not isinstance(media_type, str) or media_type not in {"image", "audio", "video"}:
            raise FileMemError(
                "Media candidate type must be image, audio or video.",
                "invalid_input", 2,
            )
        result = self.list_candidate_files(
            media_type, source_id, limit, offset, query=query,
        )
        result["media_type"] = media_type
        return result

    def list_document_candidates(
        self, source_id: str | None = None, limit: int = 8, offset: int = 0,
    ):
        """Page live-valid PDF and Office metadata for visual-document discovery."""
        return self.list_candidate_files("document", source_id, limit, offset)

    @staticmethod
    def _artifact_family_signature(path: str):
        """Normalize numbered, multi-format filenames into a conservative shape."""
        relative = PurePosixPath(path)
        stem = relative.stem
        extension = relative.suffix.lstrip(".").casefold()
        tokens = re.findall(r"\[\d{4}\]|[A-Za-z0-9]+|[^A-Za-z0-9]+", stem)
        if len(tokens) < 4:
            return None, ()
        signature = []
        identifiers = []
        for token in tokens:
            if re.fullmatch(r"\[\d{4}\]", token):
                signature.append("[year]")
            elif token.isdigit():
                if len(token) == 4 and token.startswith(("19", "20")):
                    signature.append("{year}")
                else:
                    signature.append("{id}")
                    identifiers.append(token)
            elif extension and token.casefold() == extension:
                # Filenames often repeat the representation suffix before the
                # actual extension (for example `_MP3.mp3`). Normalize only
                # that role marker; preserve other uppercase identifiers such
                # as distinct court, product or project codes.
                signature.append("{format}")
            else:
                signature.append(token.casefold())
        return (relative.parent.as_posix(), tuple(signature)), tuple(identifiers)

    def catalog_artifact_families(
        self, source_id: str, matched_paths: list[str], limit: int = 24
    ):
        """Return bounded structural filename families for discovered catalog hits.

        Membership is complete only within one source and one normalized filename
        shape. It is metadata, not proof that the family is semantically relevant.
        """
        if (not isinstance(source_id, str) or not source_id
                or not isinstance(matched_paths, list) or len(matched_paths) > 8
                or any(not isinstance(path, str) for path in matched_paths)
                or type(limit) is not int or not 1 <= limit <= 24):
            raise FileMemError("Artifact-family lookup requires a source, up to eight paths and limit 1–24.", "invalid_input", 2)
        if not matched_paths:
            return []
        with self.lock:
            metadata_validated = {}
            source = self._source(source_id)
            root = Path(source["root"])
            rows = self.store.db.execute(
                "SELECT path, status, metadata FROM file_catalog WHERE source_id=? ORDER BY path LIMIT 20001",
                (source_id,),
            ).fetchall()
            if len(rows) > 20000:
                return []
            groups = {}
            for row in rows:
                path = Path(row["path"])
                if not self._allowed(path, source) or not os.access(
                    path, os.R_OK, effective_ids=True
                ) or not self._path_metadata_current(source["id"], path, validated=metadata_validated):
                    continue
                try:
                    relative = path.relative_to(root).as_posix()
                    metadata = json.loads(row["metadata"])
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue
                signature, identifiers = self._artifact_family_signature(relative)
                if signature is None:
                    continue
                groups.setdefault(signature, []).append({
                    "source_id": source_id,
                    "path": relative,
                    "extension": str(
                        metadata.get("extension") or path.suffix
                    ).casefold().lstrip("."),
                    "status": row["status"],
                    "_identifiers": identifiers,
                })

            matched = set()
            for raw_path in matched_paths:
                candidate = PurePosixPath(raw_path).as_posix()
                signature, _ = self._artifact_family_signature(candidate)
                if signature is not None:
                    matched.add(signature)
            result = []
            for signature in sorted(matched):
                members = groups.get(signature, [])
                identifiers = {
                    item for member in members for item in member["_identifiers"]
                }
                extensions = {str(member["extension"]).casefold() for member in members}
                repeated_ids = len(identifiers) >= 2
                one_complete_multiformat_chain = (
                    len(identifiers) == 1 and len(extensions) >= 3
                    and len(members) >= 3
                )
                if (not repeated_ids and not one_complete_multiformat_chain) or len(extensions) < 2 or len(members) < 3:
                    continue
                truncated = len(members) > limit
                rendered = [
                    {key: value for key, value in member.items() if key != "_identifiers"}
                    for member in members[:limit]
                ]
                family_key = json.dumps([source_id, signature], ensure_ascii=False, separators=(",", ":"))
                result.append({
                    "family_id": hashlib.sha256(family_key.encode()).hexdigest()[:24],
                    "source_id": source_id,
                    "matched_paths": sorted(
                        path for path in matched_paths
                        if self._artifact_family_signature(path)[0] == signature
                    ),
                    "members": rendered,
                    "member_count": len(members),
                    "extensions": sorted(extensions),
                    "complete": not truncated,
                    "truncated": truncated,
                    "coverage": (
                        "Complete indexed catalog family by normalized filename shape; "
                        "this structural relation does not establish semantic relevance."
                        if not truncated else
                        "Partial indexed catalog family; additional members were omitted."
                    ),
                })
            return result
