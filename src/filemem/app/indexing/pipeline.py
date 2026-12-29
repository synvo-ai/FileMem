"""Indexing runs: scoping, worker sizing and publication."""

import json
import math
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from filemem.errors import FileMemError
from filemem.ingestion.diagnostics import diagnostic
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.core.security import open_directory
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES, metadata as metadata_text, supports
from filemem.providers.vision_gateway import vision_active
from filemem.core.security import absolute, eligible, no_links, hash_file, within
from filemem.app.limits import MAX_SCOPED_PATHS, MAX_SOURCE_FILES, MAX_SOURCE_TEXT_BYTES, MODEL_EXTRACTORS
from filemem.app.support import digest, portable_failure_reason
from filemem.app.derived.calendar_events import timestamp
from filemem.app.indexing.audio_asr import make_audio_asr
from filemem.app.indexing.file_extraction import make_file_extractor
from filemem.app.indexing.publish import make_publisher


class IndexingUseCases:
    """Indexing runs: scoping, worker sizing and publication."""

    def index(self, source_id: str | None = None, paths: list[str] | None = None):
        return self._index(source_id, paths=paths)

    def escalate_document(self, source_id: str, path: str):
        """Bring one permitted file to its full extraction layer on demand.

        Reuses the path-scoped index for a single source-relative regular file
        and returns only its document_status (state, level, reason), never file
        content. Access, exclusions and live identity are rechecked by the index
        path; model-assisted layers still require their own configured grant.
        """
        self._require_escalation_enabled()
        source = self._source(source_id)
        scoped = self._scoped_paths(source, [path])
        if not scoped or len(scoped) != 1:
            raise FileMemError(
                "Escalation requires exactly one source-relative file path.",
                "invalid_tool",
                2,
            )
        target = scoped[0]
        try:
            info = safe_stat(target)
        except OSError as exc:
            raise FileMemError(
                "Escalation target is unavailable.", "invalid_tool", 2
            ) from exc
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise FileMemError(
                "Escalation requires a single regular, non-linked file.",
                "invalid_tool",
                2,
            )
        with self.lock:
            pinned = identity(info)
            version = self._content_hash(target)
            catalog = self.store.db.execute(
                "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                (source_id, str(target)),
            ).fetchone()
            document = self.store.db.execute(
                "SELECT version FROM documents WHERE source_id=? AND path=?",
                (source_id, str(target)),
            ).fetchone()
            same_bytes = (catalog is not None
                          and tuple(json.loads(catalog[0])["signature"]) == pinned
                          and document is not None
                          and document[0] in {version, self._signature_version(target)})
        promotion = (source_id, target, version, pinned) if same_bytes else None
        self.provider_work(self._index, source_id, paths=[path], _promotion=promotion)
        return self.read_document(source_id, path)["document_status"]

    def _available_memory_bytes(self):
        try:
            with open("/proc/meminfo", encoding="ascii") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            return None

    def _ingestion_workers(self, settings):
        configured = settings.get("ingestion.workers", 0)
        if type(configured) is int and configured > 0:
            workers = configured
        else:
            try:
                cpu = len(os.sched_getaffinity(0))
            except (AttributeError, OSError):
                cpu = os.cpu_count() or 1
            workers = max(1, min(4, cpu // 4))
        budget = settings.get("ingestion.memory_budget_bytes", 0)
        reserve = 768 * 1024 * 1024
        available = (
            budget if type(budget) is int and budget > 0 else self._available_memory_bytes()
        )
        if available:
            workers = max(1, min(workers, available // reserve))
        return workers

    def _scoped_paths(self, source, paths):
        if not paths:
            return None
        if not isinstance(paths, list) or len(paths) > MAX_SCOPED_PATHS:
            raise FileMemError(
                f"Provide at most {MAX_SCOPED_PATHS} source-relative paths.",
                "budget_exhausted",
                1,
            )
        root = Path(source["root"])
        cleaned, seen = [], set()
        for raw in paths:
            if (
                not isinstance(raw, str)
                or not raw
                or len(raw) > 1000
                or "\x00" in raw
                or "\\" in raw
                or "\n" in raw
                or "\r" in raw
            ):
                raise FileMemError(
                    "Each path must be a short source-relative string.", "invalid_input", 2
                )
            candidate = Path(raw)
            if candidate.is_absolute() or raw.startswith("~"):
                raise FileMemError("Path must be source-relative.", "permission_denied", 4)
            if any(part == ".." for part in candidate.parts):
                raise FileMemError(
                    "Path may not traverse outside the source.", "permission_denied", 4
                )
            target = absolute(root / candidate)
            if not within(target, root):
                raise FileMemError(
                    "Path is outside permitted source access.", "permission_denied", 4
                )
            key = str(target)
            if key not in seen:
                seen.add(key)
                cleaned.append(target)
        return cleaned or None

    def _index(self, source_id=None, cancellation=None, job_id=None, paths=None, _promotion=None):
        from filemem.runs.action_costs import record_index_attempt
        with record_index_attempt(self, source_id=source_id, job_id=job_id,
                                  paths=paths, promotion=_promotion) as (parent, detail):
            result = self._index_work(source_id, cancellation, job_id, paths, _promotion,
                                      _usage_parent=parent)
            reports = result["sources"]
            detail["completed_sources"] = sum(r["state"] == "completed" for r in reports)
            detail["partial_sources"] = sum(r["state"] != "completed" for r in reports)
            detail["result_status"] = "partial" if detail["partial_sources"] else "completed"
            return result

    def _index_work(self, source_id=None, cancellation=None, job_id=None, paths=None, _promotion=None,
                    *, _usage_parent=None):
        if paths is not None and source_id is None:
            raise FileMemError("Scoped reindex requires a source_id.", "invalid_input", 2)
        with self.index_lock:
            with self.lock:
                selected = [self._source(source_id)] if source_id else self.sources()
            reports = []
            for source in selected:
                source_started = time.monotonic()
                source_started_at = time.time()
                with self.lock:
                    source = self._source(source["id"])
                    state = {"revision": self.store.revision()}
                    audio_settings = self.store.settings()
                    if _promotion:
                        from filemem.runs.freshness import ScopedIndexView
                        promotion_view = ScopedIndexView(self, *_promotion[:2])
                    else:
                        promotion_view = None
                metadata_files = tuple(
                    item for item in str(
                        audio_settings.get("ingestion.parser_metadata_files", "")
                    ).splitlines() if item.strip()
                )
                metadata_digest_cache = {}

                def check():
                    if cancellation is not None and cancellation.is_set():
                        raise FileMemError("Index job cancelled.", "cancelled", 1)
                    if promotion_view is not None:
                        promotion_view.check()
                        state["revision"] = promotion_view.revision
                    elif self.store.revision() != state["revision"]:
                        raise FileMemError(
                            "State changed during indexing; retry with current permissions.",
                            "state_changed",
                            4,
                        )

                def allowed(path):
                    with self.lock:
                        check()
                        return self._allowed(path, source)

                def check_copy():
                    with self.lock:
                        # Policy mutations bump the revision; no stale copy publishes.
                        check()

                audio_lock = threading.Lock()
                audio_state = {"calls": 0}
                vision_lock = threading.Lock()
                vision_state = {"calls": 0}
                vision_on = vision_active(audio_settings) and audio_settings.get(
                    "ingestion.vision.mode", "on_demand"
                ) == "eager"
                video_audio_on = audio_settings["ingestion.audio.mode"] in (
                    "vad",
                    "transcribe",
                )
                # Model-assisted suffixes: audio always, images only when a
                # vision backend is configured (otherwise they are a cheap probe),
                # and video once an audio mode is selected (subtitles stay cheap).
                # R0/R1 must not turn an unpromoted audio file into an
                # ingestion failure merely because ASR is disabled.  Keep its
                # metadata row searchable; explicit ``transcribe_audio`` (or
                # an enabled audio mode) owns the L3 promotion.
                model_suffixes = (
                    (AUDIO_SUFFIXES if audio_settings["ingestion.audio.mode"] != "off" else frozenset())
                    | (IMAGE_SUFFIXES if vision_on else frozenset())
                    | (VIDEO_SUFFIXES if video_audio_on else frozenset())
                )
                plan = []

                run_audio_asr = make_audio_asr(
                    self,
                    _usage_parent=_usage_parent,
                    audio_settings=audio_settings,
                    audio_state=audio_state,
                    check=check,
                    check_copy=check_copy,
                    job_id=job_id,
                    source=source,
                )

                extract_file = make_file_extractor(
                    self,
                    _usage_parent=_usage_parent,
                    audio_lock=audio_lock,
                    audio_settings=audio_settings,
                    check_copy=check_copy,
                    job_id=job_id,
                    metadata_files=metadata_files,
                    run_audio_asr=run_audio_asr,
                    source=source,
                    video_audio_on=video_audio_on,
                    vision_lock=vision_lock,
                    vision_on=vision_on,
                    vision_state=vision_state,
                )

                def attach_source_metadata(extraction, catalog_metadata):
                    created = catalog_metadata.get("source_created_at")
                    modified = catalog_metadata.get("source_modified_at")
                    if not created and not modified:
                        return extraction
                    workbook = catalog_metadata.get("source_metadata_workbook") or "configured workbook"
                    lines = ["[source file metadata]"]
                    if created:
                        lines.append(f"Workbook creation_date: {created}")
                    if modified:
                        lines.append(f"Workbook modification_date: {modified}")
                    lines.append(f"Metadata source: {workbook}")
                    block = "\n".join(lines)
                    segment = {
                        "locator": "source-metadata",
                        "text": block,
                        "metadata_source": workbook,
                        "metadata_sha256": catalog_metadata.get("source_metadata_sha256"),
                    }
                    return replace(
                        extraction,
                        text=block + "\n\n" + extraction.text,
                        segments=(segment, *extraction.segments),
                    )

                if not source["active"]:
                    if source_id:
                        raise FileMemError("Source is detached.", "permission_denied", 4)
                    continue
                root = Path(source["root"])
                scoped = self._scoped_paths(source, paths)
                issues, catalog, notices = [], [], []
                total_bytes = 0
                considered = 0
                if scoped is not None:

                    def scoped_walk():
                        seen = set()
                        for target in sorted(scoped, key=str):
                            try:
                                is_file = target.is_file()
                                is_dir = target.is_dir()
                            except OSError:
                                continue
                            if is_file and no_links(target):
                                if target not in seen:
                                    seen.add(target)
                                    yield target
                            elif is_dir and no_links(target):
                                for directory, dirs, files in os.walk(
                                    target, followlinks=False
                                ):
                                    dirs[:] = sorted(
                                        d for d in dirs if allowed(Path(directory) / d)
                                    )
                                    for name in sorted(files):
                                        child = Path(directory) / name
                                        if child not in seen:
                                            seen.add(child)
                                            yield child

                    discovered = scoped_walk()
                elif root.is_file():
                    discovered = iter([root])
                elif root.is_dir() and no_links(root):

                    def walk():
                        for directory, dirs, files in os.walk(root, followlinks=False):
                            dirs[:] = sorted(
                                d for d in dirs if allowed(Path(directory) / d)
                            )
                            for name in sorted(files):
                                yield Path(directory) / name

                    discovered = walk()
                else:
                    discovered = iter([])
                    issues.append({"reason": "source_unavailable"})
                for path in discovered:
                    if not allowed(path):
                        continue
                    considered += 1
                    if considered > MAX_SOURCE_FILES:
                        issues.append({"reason": "20000_file_limit"})
                        break
                    try:
                        info = safe_stat(path)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            continue
                    except OSError:
                        issues.append({"reason": "file_unavailable"})
                        continue
                    metadata = {
                        "name": path.name,
                        "dir": None if path == root else path.parent.relative_to(root).as_posix(),
                        "n_pages": None,
                        "n_slides": None,
                        "n_sheets": None,
                        "gps_lat": None,
                        "gps_lon": None,
                        "place": None,
                        "location_provenance": {"status": "unavailable", "reason": "no_explicit_workbook_match"},
                        "size_bytes": info.st_size,
                        "mtime_ns": info.st_mtime_ns,
                        "ctime_ns": info.st_ctime_ns,
                        "birthtime_ns": getattr(info, "st_birthtime_ns", None),
                        "observed_at": datetime.now(timezone.utc).isoformat(),
                        "extension": path.suffix.lower(),
                        "signature": identity(info),
                    }
                    if metadata_files:
                        metadata["source_metadata_match"] = "unavailable"
                        metadata["source_metadata_inputs"] = []
                        metadata["source_metadata_profile_sha256"] = self._metadata_profile_digest(metadata_files)
                        try:
                            from portable_file_parser.location import lookup_location

                            workbooks = []
                            for value in metadata_files:
                                workbook = absolute(value)
                                if not eligible(workbook, Path(workbook.anchor), self._denies(), self.root):
                                    raise FileMemError("Configured metadata access denied.", "permission_denied", 4)
                                workbook_stat = workbook.stat()
                                cache_key = (
                                    str(workbook), workbook_stat.st_dev, workbook_stat.st_ino,
                                    workbook_stat.st_size, workbook_stat.st_mtime_ns,
                                    workbook_stat.st_ctime_ns,
                                )
                                if cache_key not in metadata_digest_cache:
                                    metadata_digest_cache[cache_key] = hash_file(
                                        workbook, max_bytes=16 * 1024 * 1024
                                    )
                                workbook_digest = metadata_digest_cache[cache_key]
                                workbooks.append((workbook, workbook_digest, cache_key[1:]))
                                metadata["source_metadata_inputs"].append({
                                    "name": workbook.name, "sha256": workbook_digest,
                                })
                            record, metadata_warnings = lookup_location(
                                path, metadata_files, MAX_SOURCE_FILES
                            )
                            for workbook, _, signature in workbooks:
                                current = workbook.stat()
                                if signature != (
                                    current.st_dev, current.st_ino, current.st_size,
                                    current.st_mtime_ns, current.st_ctime_ns,
                                ):
                                    raise FileMemError("Configured metadata changed during lookup.")
                            if metadata_warnings:
                                metadata["source_metadata_warnings"] = metadata_warnings
                            if record is not None and not metadata_warnings:
                                candidates = [sha for book, sha, _ in workbooks if book.name == record.source]
                                if len(candidates) == 1:
                                    metadata.update({
                                        "source_created_at": record.creation_date,
                                        "source_modified_at": record.modification_date,
                                        "source_metadata_workbook": record.source,
                                        "source_metadata_sha256": candidates[0],
                                        "source_metadata_match": "matched",
                                    })
                                    for field, value, bound in (
                                        ("gps_lat", record.latitude, 90),
                                        ("gps_lon", record.longitude, 180),
                                    ):
                                        if (type(value) in {int, float} and math.isfinite(value)
                                                and -bound <= value <= bound):
                                            metadata[field] = value
                                    if isinstance(record.location, str) and 0 < len(record.location.strip()) <= 4096:
                                        metadata["place"] = record.location.strip()
                                    known = any(metadata[field] is not None for field in ("gps_lat", "gps_lon", "place"))
                                    metadata["location_provenance"] = {
                                        "producer": "builtin.workbook_location",
                                        "version": "1",
                                        "status": "source_assertion" if known else "unavailable",
                                        "method": "explicit_workbook_fields",
                                        "workbook": record.source,
                                        "sha256": candidates[0],
                                        "unknown_fields": [field for field in ("gps_lat", "gps_lon", "place") if metadata[field] is None],
                                    }
                                else:
                                    metadata["source_metadata_match"] = "ambiguous"
                                    metadata.setdefault("source_metadata_warnings", []).append(
                                        "Configured metadata workbook names do not identify one provenance source."
                                    )
                            else:
                                metadata["source_metadata_match"] = (
                                    "ambiguous" if any(w.startswith("Location metadata is ambiguous for ")
                                                       for w in metadata_warnings)
                                    else "unavailable" if metadata_warnings else "miss"
                                )
                        except (ImportError, OSError, ValueError, FileMemError) as exc:
                            metadata["source_metadata_match"] = "unavailable"
                            metadata["source_metadata_warnings"] = [
                                f"Configured source metadata unavailable ({type(exc).__name__})."
                            ]
                    entry = [
                        digest(source["id"] + str(path)),
                        source["id"],
                        str(path),
                        metadata,
                        "unsupported",
                        "unsupported_format",
                    ]
                    catalog.append(entry)
                    if not supports(path):
                        # A wrong or missing extension may hide a known type: a
                        # bounded header is inspected and, when it resolves to a
                        # real extractor, the file is upgraded. Otherwise only OS
                        # metadata is kept and the body is never extracted.
                        if self._extraction_kind(path) == path.suffix.lower():
                            plan.append(("metadata", path, info, entry, metadata))
                            continue
                    plan.append(("extract", path, info, entry, metadata))
                removed = 0

                publish = make_publisher(
                    self,
                    _promotion=_promotion,
                    allowed=allowed,
                    check=check,
                    issues=issues,
                    promotion_view=promotion_view,
                    scoped=scoped,
                    source=source,
                    state=state,
                )

                # Layer 1: operating-system metadata for every permitted file, so the
                # source becomes searchable immediately. WAV/MP3 may receive a
                # bounded local container probe; speech payload is never decoded here.
                l1_documents = []
                for item in plan:
                    _, path, info, entry, metadata = item
                    def check_inventory():
                        check_copy()
                        if not allowed(path):
                            raise FileMemError("Source access changed.", "permission_denied", 4)

                    inventory = self._probe_document_inventory(path, info, check_inventory)
                    metadata["native_inventory"] = inventory
                    if inventory.get("status") == "measured":
                        field = {"pdf": "n_pages", "pptx": "n_slides", "xlsx": "n_sheets"}[inventory["kind"]]
                        metadata[field] = inventory["count"]
                    duration_metadata = None
                    if path.suffix.lower() in AUDIO_SUFFIXES:
                        duration_metadata = self._probe_audio_duration(
                            path, info, check_copy,
                        )
                        if duration_metadata.get("status") == "measured":
                            metadata["duration_seconds"] = duration_metadata[
                                "duration_seconds"
                            ]
                            metadata["duration_provenance"] = {
                                "producer": duration_metadata["producer"],
                                "version": duration_metadata["version"],
                                "status": "measured",
                            }
                        else:
                            metadata["duration_probe"] = duration_metadata
                    self._probe_catalog_fields(path, info, check_inventory, metadata)
                    self._project_original_time(metadata)
                    extraction = metadata_text(
                        path,
                        size_bytes=info.st_size,
                        modified=timestamp(info.st_mtime_ns),
                        created=timestamp(getattr(info, "st_birthtime_ns", None)),
                        observed_at=metadata["observed_at"],
                    )
                    if duration_metadata and duration_metadata.get("status") == "measured":
                        duration_unit = {
                            "locator": "media:duration",
                            "text": (
                                f"Duration: {duration_metadata['duration_seconds']:.6f} seconds."
                            ),
                            "duration_seconds": duration_metadata["duration_seconds"],
                            "producer": duration_metadata["producer"],
                            "producer_version": duration_metadata["version"],
                        }
                        extraction = replace(
                            extraction,
                            text=extraction.text + "\n" + duration_unit["text"],
                            segments=(*extraction.segments, duration_unit),
                        )
                    content_hash = self._signature_version(path, info)
                    entry[4:] = ["metadata", "metadata_only"]
                    metadata.update(
                        {
                            "content_hash": content_hash,
                            "extractor": extraction.extractor,
                            "extractor_version": extraction.extractor_version,
                            "warnings": extraction.warnings,
                            "notices": extraction.notices,
                            "segments": len(extraction.segments),
                            "annotations": len(extraction.annotations),
                            "level": 1,
                        }
                    )
                    if extraction.notices:
                        notices.append(
                            {"path": str(path), "messages": extraction.notices}
                        )
                    l1_documents.append((str(path), content_hash, extraction, 1))
                removed += publish(catalog, l1_documents, full_replace=True)
                # R0 and deterministic R1 are the initial memory in both eager
                # and lazy modes. Lazy mode defers only model-assisted R2+
                # perception (audio/image/video), not native text extraction.
                # Layer 2: deterministic local parsers replace each supported
                # non-audio file's metadata row with its extracted text.
                l2_items = [
                    item
                    for item in plan
                    if item[0] == "extract"
                    # Audio is never a deterministic text layer.  When ASR is
                    # off it remains at metadata; when enabled it is handled
                    # by the L3 audio worker below.
                    and item[1].suffix.lower() not in AUDIO_SUFFIXES
                    and item[1].suffix.lower() not in model_suffixes
                ]
                if l2_items:
                    workers = self._ingestion_workers(audio_settings)
                    executor = (
                        ThreadPoolExecutor(max_workers=workers)
                        if workers > 1 and len(l2_items) > 1
                        else None
                    )
                    processed = []
                    l2_documents = []
                    try:
                        futures = {}
                        if executor is not None:
                            for position, item in enumerate(l2_items):
                                futures[position] = executor.submit(
                                    extract_file, item[1], item[2]
                                )
                        for position, item in enumerate(l2_items):
                            _, path, info, entry, metadata = item
                            processed.append(entry)
                            try:
                                outcome = (
                                    futures[position].result()
                                    if executor is not None
                                    else extract_file(path, info)
                                )
                            except FileMemError as exc:
                                if exc.code in {"cancelled", "state_changed"}:
                                    raise
                                reason = portable_failure_reason(exc) if (
                                    audio_settings.get("ingestion.parser_backend") == "portable"
                                    and str(exc).startswith("Portable parser")
                                ) else "parser_error"
                                outcome = ("failed", reason, diagnostic(reason))
                            except Exception as exc:
                                reason = (
                                    "parser_portable_unexpected"
                                    if audio_settings.get("ingestion.parser_backend") == "portable"
                                    else "parser_error"
                                )
                                outcome = ("failed", reason, diagnostic(reason, exception_type=type(exc).__name__))
                            if outcome[0] == "failed":
                                _, reason, detail = outcome
                                entry[4:] = ["failed", reason]
                                metadata["diagnostic"] = detail
                                metadata["level"] = 2
                                issues.append(
                                    {
                                        "path": str(path),
                                        "reason": reason,
                                        "diagnostic": detail,
                                    }
                                )
                                continue
                            _, content_hash, extraction, text = outcome
                            extraction = attach_source_metadata(extraction, metadata)
                            text = extraction.text
                            total_bytes += len(text.encode("utf-8"))
                            if total_bytes > MAX_SOURCE_TEXT_BYTES:
                                entry[4:] = ["failed", "source_text_limit"]
                                metadata["level"] = 2
                                issues.append({"reason": "source_text_limit"})
                                break
                            entry[4:] = ["ready", None]
                            if extraction.notices:
                                notices.append(
                                    {"path": str(path), "messages": extraction.notices}
                                )
                            if extraction.warnings:
                                issues.append(
                                    {
                                        "path": str(path),
                                        "reason": "extraction_warnings",
                                        "warnings": extraction.warnings,
                                    }
                                )
                            level = (
                                3
                                if extraction.extractor in MODEL_EXTRACTORS
                                else 2
                            )
                            metadata.update(
                                {
                                    "content_hash": content_hash,
                                    "extractor": extraction.extractor,
                                    "extractor_version": extraction.extractor_version,
                                    "warnings": extraction.warnings,
                                    "notices": extraction.notices,
                                    "segments": len(extraction.segments),
                                    "annotations": len(extraction.annotations),
                                    "level": level,
                                }
                            )
                            l2_documents.append((str(path), content_hash, extraction, level))
                    finally:
                        if executor is not None:
                            executor.shutdown(wait=False, cancel_futures=True)
                    removed += publish(processed, l2_documents, full_replace=False)

                # Layer 3: model-assisted extraction (audio VAD/ASR today) under its
                # own grant replaces the metadata row for the files it handles.
                l3_items = [
                    item
                    for item in plan
                    if item[0] == "extract"
                    and item[1].suffix.lower() in model_suffixes
                ]
                lazy_model_processing = paths is None and audio_settings.get(
                    "ingestion.index.mode", "eager"
                ) != "eager"
                if l3_items and not lazy_model_processing:
                    processed = []
                    l3_documents = []
                    for item in l3_items:
                        _, path, info, entry, metadata = item
                        processed.append(entry)
                        try:
                            outcome = extract_file(path, info)
                        except FileMemError as exc:
                            if exc.code in {"cancelled", "state_changed"}:
                                raise
                            reason = portable_failure_reason(exc) if (
                                audio_settings.get("ingestion.parser_backend") == "portable"
                                and str(exc).startswith("Portable parser")
                            ) else "parser_error"
                            outcome = ("failed", reason, diagnostic(reason))
                        except Exception as exc:
                            reason = (
                                "parser_portable_unexpected"
                                if audio_settings.get("ingestion.parser_backend") == "portable"
                                else "parser_error"
                            )
                            outcome = ("failed", reason, diagnostic(reason, exception_type=type(exc).__name__))
                        if outcome[0] == "failed":
                            _, reason, detail = outcome
                            entry[4:] = ["failed", reason]
                            metadata["diagnostic"] = detail
                            metadata["level"] = 3
                            issues.append(
                                {
                                    "path": str(path),
                                    "reason": reason,
                                    "diagnostic": detail,
                                }
                            )
                            continue
                        _, content_hash, extraction, text = outcome
                        extraction = attach_source_metadata(extraction, metadata)
                        text = extraction.text
                        total_bytes += len(text.encode("utf-8"))
                        if total_bytes > MAX_SOURCE_TEXT_BYTES:
                            entry[4:] = ["failed", "source_text_limit"]
                            metadata["level"] = 3
                            issues.append({"reason": "source_text_limit"})
                            break
                        entry[4:] = ["ready", None]
                        if extraction.notices:
                            notices.append(
                                {"path": str(path), "messages": extraction.notices}
                            )
                        if extraction.warnings:
                            issues.append(
                                {
                                    "path": str(path),
                                    "reason": "extraction_warnings",
                                    "warnings": extraction.warnings,
                                }
                            )
                        level = (
                            3 if extraction.extractor in MODEL_EXTRACTORS else 2
                        )
                        metadata.update(
                            {
                                "content_hash": content_hash,
                                "extractor": extraction.extractor,
                                "extractor_version": extraction.extractor_version,
                                "warnings": extraction.warnings,
                                "notices": extraction.notices,
                                "segments": len(extraction.segments),
                                "annotations": len(extraction.annotations),
                                "level": level,
                            }
                        )
                        l3_documents.append((str(path), content_hash, extraction, level))
                    removed += publish(processed, l3_documents, full_replace=False)

                with self.lock:
                    self._rebuild_events(source["id"])
                    self._rebuild_entities(source["id"])
                    if _promotion is None and scoped is None:
                        self._snapshot_directories(source, check)
                    documents = self.store.db.execute(
                        "SELECT COUNT(*) FROM documents WHERE source_id=?",
                        (source["id"],),
                    ).fetchone()[0]

                reports.append(
                    {
                        "source_id": source["id"],
                        "documents": documents,
                        "cataloged_files": len(catalog),
                        "state": "partial" if issues else "completed",
                        "issues": issues,
                        "notices": notices,
                        "scope": (
                            "full"
                            if scoped is None
                            else [p.relative_to(root).as_posix() for p in scoped]
                        ),
                        "removed": removed,
                    }
                )
                self._record_usage(
                    source_id=source["id"],
                    job_id=job_id,
                    path=None,
                    operation="index",
                    backend=None,
                    model=None,
                    destination=None,
                    started_at=source_started_at,
                    duration_ms=(time.monotonic() - source_started) * 1000,
                    request_bytes=total_bytes,
                    detail={
                        "documents": documents,
                        "cataloged_files": len(catalog),
                        "asr_calls": audio_state["calls"],
                        "vision_calls": vision_state["calls"],
                        "state": "partial" if issues else "completed",
                        "scope": "full" if scoped is None else "scoped",
                        "stage": "build",
                        "status": "partial" if issues else "completed",
                        "metric": "index_action_wall_ms",
                        "accounting_role": "envelope",
                        "parent_usage_id": _usage_parent,
                    },
                )
            return {"sources": reports, "watching": False}

    def _snapshot_directories(self, source, check):
        """Persist bounded no-follow directory observations, never source content."""
        root = Path(source["root"])
        if not self._allowed(root, source):
            return
        try:
            if not stat.S_ISDIR(safe_stat(root).st_mode):
                with self.store.db:
                    self.store.db.execute("DELETE FROM directory_catalog WHERE source_id=?", (source["id"],))
                return
        except OSError:
            return
        pending, rows, visited, truncated = [root], [], 0, False
        while pending:
            check()
            directory = pending.pop()
            if not self._allowed(directory, source) or not os.access(directory, os.R_OK | os.X_OK, effective_ids=True):
                continue
            try:
                with open_directory(directory) as descriptor:
                    before = identity(os.fstat(descriptor))
                    children = []
                    with os.scandir(descriptor) as entries:
                        for entry in entries:
                            visited += 1
                            if visited > MAX_SOURCE_FILES:
                                truncated = True
                                break
                            child = directory / entry.name
                            if self._allowed(child, source) and entry.is_dir(follow_symlinks=False):
                                children.append(child)
                    if before != identity(safe_stat(directory)):
                        truncated = True
                        continue
                    rows.append((str(directory), before))
                    pending.extend(sorted(children, reverse=True))
            except (OSError, FileMemError):
                truncated = True
            if truncated:
                break
        with self.store.db:
            self.store.db.execute("DELETE FROM directory_catalog WHERE source_id=?", (source["id"],))
            self.store.db.executemany(
                "INSERT INTO directory_catalog VALUES(?, ?, ?)",
                [(source["id"], path, json.dumps({"signature": signature,
                    "scan_truncated": truncated, "observed_at": datetime.now(timezone.utc).isoformat()}))
                 for path, signature in rows],
            )
