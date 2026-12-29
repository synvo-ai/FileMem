"""Derived event map: rebuild, timeline and pattern checks."""

import csv
import io
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from filemem.files.calendar_time import WALL_BASES, wall_text
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.app.limits import (
    CHAT_MESSAGE_LINE,
    EVENT_DATE_HEADER,
    EVENT_SCAN_ORDER,
    EVENT_TITLE_CONTEXT,
    MAP_DATE,
    MAX_AGGREGATE_ROWS,
    MAX_DERIVED_EVENTS_PER_DOCUMENT,
)
from filemem.app.support import digest
from filemem.app.derived.calendar_events import event_time_ns, media_capture_time, timestamp, iso_to_ns, calendar_dates, calendar_ledger_annotations, calendar_recurrences


class EventUseCases:
    """Derived event map: rebuild, timeline and pattern checks."""

    def _rebuild_events(self, source_id):
        """Derive one source's deterministic event ledger from published state.

        Caller holds ``self.lock``. Events come only from published catalog,
        extraction and native annotations; no source file is opened and no model
        is involved. Derived text rows retain their canonical document/line locus.
        """
        rows = []

        def append_event(
            event_id, catalog_id, path, kind, summary, start, end, locator,
            producer, *, place=None, actors=(), subject_entity=None,
            fidelity="R1", derived_from=None, time_basis=None,
            wall_start=None, wall_end=None,
        ):
            if time_basis is None:
                time_basis = "instant" if start is not None else "unknown"
            rows.append((
                event_id, source_id, catalog_id, path, kind, summary,
                start, end, locator, producer, place,
                json.dumps(list(actors), ensure_ascii=False), subject_entity,
                fidelity, derived_from, time_basis, wall_start, wall_end,
            ))

        with self.store.db:
            self.store.db.execute("DELETE FROM events WHERE source_id=?", (source_id,))
            for row in self.store.db.execute(
                "SELECT path, metadata FROM file_catalog WHERE source_id=?",
                (source_id,),
            ):
                catalog_id = digest(source_id + row["path"])
                metadata = json.loads(row["metadata"])
                name = Path(row["path"]).name
                source_created = event_time_ns(metadata.get("source_created_at"))
                source_modified = event_time_ns(metadata.get("source_modified_at"))
                metadata_source = metadata.get("source_metadata_workbook")
                if source_created is not None:
                    append_event(
                        digest(f"{catalog_id}\0created\0{source_created}"),
                        catalog_id, row["path"], "created", name, source_created, None,
                        "source-metadata", "builtin.source_metadata", fidelity="R0",
                        derived_from=(
                            f"workbook:{metadata_source}:{metadata.get('source_metadata_sha256')}"
                            if metadata_source else f"catalog:{catalog_id}"
                        ),
                    )
                elif metadata.get("birthtime_ns") is not None:
                    # Filesystem birth time is only a fallback when no authoritative
                    # source timestamp is configured; POSIX ctime is never creation.
                    moment = int(metadata["birthtime_ns"])
                    append_event(
                        digest(f"{catalog_id}\0created\0{moment}"),
                        catalog_id, row["path"], "created", name, moment, None,
                        None, "builtin.fsmeta", fidelity="R0",
                        derived_from=f"catalog:{catalog_id}",
                    )
                if source_modified is not None:
                    append_event(
                        digest(f"{catalog_id}\0source_modified\0{source_modified}"),
                        catalog_id, row["path"], "source_modified", name,
                        source_modified, None, "source-metadata",
                        "builtin.source_metadata", fidelity="R0",
                        derived_from=(
                            f"workbook:{metadata_source}:{metadata.get('source_metadata_sha256')}"
                            if metadata_source else f"catalog:{catalog_id}"
                        ),
                    )
                filesystem_modified = metadata.get("mtime_ns")
                if filesystem_modified is not None:
                    append_event(
                        digest(f"{catalog_id}\0modified\0{filesystem_modified}"),
                        catalog_id, row["path"], "modified", name,
                        int(filesystem_modified), None, None, "builtin.fsmeta",
                        fidelity="R0", derived_from=f"catalog:{catalog_id}",
                    )
            for row in self.store.db.execute(
                "SELECT d.id, d.path, ed.payload, et.extractor, et.extractor_version FROM extraction_details ed "
                "JOIN documents d ON d.id=ed.document_id "
                "LEFT JOIN extracted_text et ON et.document_id=d.id WHERE d.source_id=?",
                (source_id,),
            ):
                try:
                    annotations = json.loads(row["payload"]).get("annotations", [])
                except (TypeError, ValueError):
                    continue
                for ordinal, annotation in enumerate(calendar_ledger_annotations(annotations)):
                    if not isinstance(annotation, dict):
                        continue
                    locator = annotation.get("locator")
                    if annotation.get("kind") == "calendar_event":
                        producer = f"{row['extractor'] or 'unknown'}@{row['extractor_version'] or 'unknown'}/calendar-time-v3"
                        basis = annotation.get("calendar_basis")
                        wall = basis in WALL_BASES
                        start = None if wall else iso_to_ns(annotation.get("start"))
                        end = None if wall else iso_to_ns(annotation.get("end"))
                        excluded = {moment.isoformat() for moment in calendar_dates(annotation.get("exdate"))}
                        initial_excluded = (
                            annotation.get("start") in excluded if wall
                            else start in {iso_to_ns(moment) for moment in excluded}
                        )
                        actor_values = list(dict.fromkeys(
                            item.get("address")
                            for item in annotations
                            if isinstance(item, dict)
                            and item.get("kind") == "entity"
                            and item.get("entity_kind") == "email"
                            and item.get("locator") == locator
                            and item.get("address")
                        ))
                        time_fields = {
                            "time_basis": basis if wall else None,
                            "wall_start": wall_text(annotation.get("start"), basis) if wall else None,
                            "wall_end": wall_text(annotation.get("end"), basis) if wall else None,
                        }
                        if not initial_excluded:
                            append_event(
                                digest(f"{row['id']}\0calendar\0{ordinal}\0{start}\0{end}"),
                                row["id"], row["path"], "calendar_event",
                                annotation.get("summary"), start, end, locator,
                                producer, place=annotation.get("location"),
                                actors=actor_values, fidelity="R1",
                                derived_from=f"document:{row['id']}", **time_fields,
                            )
                        for occurrence, occurrence_start, occurrence_end in calendar_recurrences(
                            annotation.get("start"),
                            annotation.get("end"),
                            annotation.get("rrule"),
                            annotation.get("rdate"),
                            annotation.get("exdate"),
                            None if wall else annotation.get("calendar_tzid"),
                            None if wall else annotation.get("calendar_zone"),
                        ):
                            if wall:
                                occurrence_fields = {
                                    "time_basis": basis,
                                    "wall_start": wall_text(occurrence_start, basis),
                                    "wall_end": wall_text(occurrence_end, basis),
                                }
                                occurrence_start = occurrence_end = None
                            else:
                                occurrence_fields = {}
                            append_event(
                                digest(f"{row['id']}\0calendar\0{ordinal}\0{occurrence}"),
                                row["id"], row["path"], "calendar_event",
                                annotation.get("summary"),
                                iso_to_ns(occurrence_start),
                                iso_to_ns(occurrence_end),
                                f"{locator}/occurrence:{occurrence}",
                                producer, place=annotation.get("location"),
                                actors=actor_values, fidelity="R1",
                                derived_from=f"document:{row['id']}", **occurrence_fields,
                            )
                    elif annotation.get("kind") == "email_event":
                        start = event_time_ns(annotation.get("date"))
                        if start is None:
                            continue
                        actors = annotation.get("actors")
                        if not isinstance(actors, list):
                            actors = []
                        message_id = annotation.get("message_id") or ordinal
                        append_event(
                            digest(f"{row['id']}\0email\0{message_id}\0{start}"),
                            row["id"], row["path"], "email_sent_received",
                            annotation.get("subject"), start, None,
                            locator or "message:headers", "builtin.eml",
                            # Participants are not enough to infer who an email
                            # event is about (or who authored it).
                            actors=actors[:64],
                            fidelity="R1", derived_from=f"document:{row['id']}",
                        )
                    elif annotation.get("kind") == "media_captured":
                        start, wall_start = media_capture_time(annotation.get("date"), annotation.get("offset"))
                        if start is None and wall_start is None:
                            continue
                        append_event(
                            digest(f"{row['id']}\0media-captured\0{start if start is not None else wall_start}"),
                            row["id"], row["path"], "media_captured",
                            Path(row["path"]).name, start, None,
                            locator or "image:metadata",
                            str(annotation.get("producer") or "portable.image.metadata"),
                            place=annotation.get("place"), fidelity="R0",
                            derived_from=f"document:{row['id']}",
                            time_basis=None if start is not None else "floating",
                            wall_start=wall_start,
                        )

            # CSV rows with an explicitly named date/time column are ledger
            # events. Structured output uses retained source rows, never Markdown.
            for document in self.store.db.execute(
                "SELECT d.id, d.path, t.text, t.extractor, ed.payload FROM extracted_text t "
                "JOIN documents d ON d.id=t.document_id "
                "LEFT JOIN extraction_details ed ON ed.document_id=d.id "
                "WHERE d.source_id=? AND lower(d.path) GLOB '*.csv' "
                "AND length(t.text)<=2097152",
                (source_id,),
            ):
                try:
                    if document["extractor"] == "portable.csv":
                        details = json.loads(document["payload"] or "{}")
                        tables = [item["rows"] for item in details.get("annotations", [])
                                  if isinstance(item, dict) and item.get("kind") == "csv_records"
                                  and isinstance(item.get("rows"), list)]
                        records = iter(tables[0] if len(tables) == 1 else [])
                    else:
                        records = csv.reader(io.StringIO(document["text"] or ""))
                    header = next(records, [])
                    keys = [item.strip().lstrip("\ufeff").casefold() for item in header]
                    if document["extractor"] == "portable.csv" and (
                        not all(keys) or len(set(keys)) != len(keys)
                    ):
                        continue
                    date_indices = [
                        i for i, key in enumerate(keys)
                        if key in {"date", "event date", "timestamp", "datetime", "recorded_at", "created_at"}
                    ]
                    if not date_indices:
                        continue
                    text_indices = [
                        i for i, key in enumerate(keys)
                        if key in {"event", "activity", "title", "description", "summary"}
                    ]
                    actor_indices = [
                        i for i, key in enumerate(keys)
                        if key in {"actor", "person", "speaker", "email", "owner"}
                    ]
                    place_indices = [
                        i for i, key in enumerate(keys)
                        if key in {"place", "location", "venue"}
                    ]
                    for row_number, values in enumerate(records, 2):
                        if row_number > MAX_DERIVED_EVENTS_PER_DOCUMENT + 1:
                            break
                        if len(values) != len(keys):
                            continue
                        raw_date = next((values[i] for i in date_indices if values[i].strip()), "")
                        start = event_time_ns(raw_date)
                        if start is None:
                            continue
                        summary = next((values[i].strip() for i in text_indices if values[i].strip()), None)
                        actors = list(dict.fromkeys(
                            values[i].strip() for i in actor_indices if values[i].strip()
                        ))[:32]
                        subject_entity = (
                            actors[0].casefold() if len(actors) == 1 else None
                        )
                        place = next((values[i].strip() for i in place_indices if values[i].strip()), None)
                        locator = f"csv:row:{row_number}"
                        append_event(
                            digest(f"{document['id']}\0csv\0{row_number}\0{start}"),
                            document["id"], document["path"], "csv_row",
                            summary, start, None, locator, "builtin.csv.event",
                            place=place, actors=actors,
                            subject_entity=subject_entity, fidelity="R1",
                            derived_from=f"document:{document['id']}",
                        )
                except (csv.Error, UnicodeError, TypeError, ValueError, AttributeError):
                    continue

            # Explicit date headers near the start of text are source facts at
            # R1. Generic prose dates are not guessed into ledger events.
            for document in self.store.db.execute(
                "SELECT d.id, d.path, t.text FROM extracted_text t "
                "JOIN documents d ON d.id=t.document_id "
                "WHERE d.source_id=? AND length(t.text)<=2097152 "
                "AND lower(d.path) NOT GLOB '*.csv' AND lower(d.path) NOT GLOB '*.eml'",
                (source_id,),
            ):
                body_lines = (document["text"] or "").splitlines()
                for line_number, line in enumerate(body_lines[:8], 1):
                    match = EVENT_DATE_HEADER.match(line)
                    raw_date = match.group(1) if match is not None else None
                    if raw_date is None and EVENT_TITLE_CONTEXT.search(line):
                        title_date = MAP_DATE.search(line)
                        raw_date = title_date.group(0) if title_date is not None else None
                    if raw_date is None:
                        continue
                    start = event_time_ns(raw_date)
                    if start is None:
                        continue
                    append_event(
                        digest(f"{document['id']}\0date-header\0{line_number}\0{start}"),
                        document["id"], document["path"], "document_date",
                        line.strip()[:500], start, None,
                        f"line:{line_number}", "builtin.date_header",
                        fidelity="R1", derived_from=f"document:{document['id']}",
                    )
                chat_messages = []
                for line_number, line in enumerate(body_lines, 1):
                    match = CHAT_MESSAGE_LINE.fullmatch(line)
                    if match is None:
                        continue
                    start = event_time_ns(match.group("stamp"))
                    if start is not None:
                        chat_messages.append((
                            line_number, start, match.group("actor").strip(),
                            match.group("text").strip(),
                        ))
                    if len(chat_messages) >= MAX_DERIVED_EVENTS_PER_DOCUMENT:
                        break
                if len(chat_messages) >= 2:
                    session_index = 0
                    session_start = None
                    previous = None
                    session_message = 0
                    for line_number, start, actor, text in chat_messages:
                        if previous is None or start - previous > 8 * 60 * 60 * 1_000_000_000:
                            session_index += 1
                            session_start = start
                            session_message = 0
                        session_message += 1
                        previous = start
                        session_key = digest(
                            f"{document['id']}\0chat-session\0{session_index}\0{session_start}"
                        )[:16]
                        locator = f"chat:session:{session_key}/message:{session_message}"
                        append_event(
                            digest(f"{document['id']}\0chat-message\0{line_number}\0{start}"),
                            document["id"], document["path"], "chat_message",
                            text[:500], start, None, locator, "builtin.chat.regex",
                            actors=(actor,), subject_entity=actor.casefold(), fidelity="R1",
                            derived_from=f"document:{document['id']}",
                        )
            if rows:
                self.store.db.executemany(
                    "INSERT INTO events(id, source_id, catalog_id, path, kind, summary, "
                    "t_start_ns, t_end_ns, locator, producer, place, actors, "
                    "subject_entity, fidelity, derived_from, time_basis, wall_start, wall_end) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
                )

    def _event_source_current(self, row, source, validated):
        """Validate this event's file binding within one locked read pass."""
        path = Path(row["path"])
        try:
            if not self._allowed(path, source) or not os.access(path, os.R_OK, effective_ids=True):
                return False
            before = identity(safe_stat(path))
            key = (source["id"], row["catalog_id"], str(path))
            if key not in validated:
                binding = self.store.db.execute(
                    "SELECT f.metadata, d.version FROM file_catalog f "
                    "LEFT JOIN documents d ON d.id=f.id AND d.source_id=f.source_id AND d.path=f.path "
                    "WHERE f.id=? AND f.source_id=? AND f.path=?",
                    (row["catalog_id"], source["id"], str(path)),
                ).fetchone()
                if binding is None:
                    return False
                metadata = json.loads(binding["metadata"])
                validated[key] = [tuple(metadata["signature"]), binding["version"], False, metadata]
            signature, version, content_checked, metadata = validated[key]
            if not self._source_metadata_current(metadata, validated=validated):
                return False
            if before != signature:
                return False
            if row["fidelity"] != "R0" and not content_checked:
                if version is None or (
                    self._content_hash(path) != version
                    and self._signature_version(path, info=safe_stat(path)) != version
                ):
                    return False
                if identity(safe_stat(path)) != before:
                    return False
                validated[key][2] = True
            return (
                self._allowed(path, source)
                and os.access(path, os.R_OK, effective_ids=True)
                and identity(safe_stat(path)) == before
            )
        except (OSError, UnicodeError, FileMemError, ValueError, TypeError, KeyError):
            return False

    def timeline(
        self,
        source_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        limit: int = 50,
    ):
        """Read-only deterministic event ledger; not proof of absence or totals."""
        if type(limit) is not int or not 1 <= limit <= 500:
            raise FileMemError("Timeline limit must be 1–500.")
        start_ns = end_ns = None
        if start is not None:
            start_ns = iso_to_ns(start)
            if start_ns is None:
                raise FileMemError(
                    "Timeline start must be an ISO-8601 timestamp.",
                    "invalid_tool",
                    2,
                )
        if end is not None:
            end_ns = iso_to_ns(end)
            if end_ns is None:
                raise FileMemError(
                    "Timeline end must be an ISO-8601 timestamp.", "invalid_input", 2
                )
        with self.lock:
            selected = [self._source(source_id)] if source_id else self.sources()
            result, skipped, truncated = [], 0, False
            validated = {}
            for source in selected:
                query = (
                    "SELECT catalog_id, path, kind, summary, t_start_ns, t_end_ns, locator, "
                    "producer, place, actors, subject_entity, fidelity, derived_from, "
                    "time_basis, wall_start, wall_end "
                    "FROM events WHERE source_id=?"
                )
                args: list = [source["id"]]
                if start_ns is not None:
                    query += " AND t_start_ns >= ?"
                    args.append(start_ns)
                if end_ns is not None:
                    query += " AND t_start_ns <= ?"
                    args.append(end_ns)
                query += " ORDER BY " + EVENT_SCAN_ORDER + " LIMIT 5001"
                for position, row in enumerate(self.store.db.execute(query, args)):
                    if position == 5000:
                        truncated = True
                        break
                    path = Path(row["path"])
                    if not self._event_source_current(row, source, validated):
                        skipped += 1
                        continue
                    if len(result) >= limit:
                        truncated = True
                        break
                    result.append(
                        {
                            "source_id": source["id"],
                            "path": path.relative_to(Path(source["root"])).as_posix(),
                            "kind": row["kind"],
                            "summary": row["summary"],
                            "start": timestamp(row["t_start_ns"]),
                            "end": timestamp(row["t_end_ns"]),
                            "locator": row["locator"],
                            "producer": row["producer"],
                            "place": row["place"],
                            "actors": self._event_actors(row["actors"]),
                            "subject_entity": row["subject_entity"],
                            "fidelity": row["fidelity"],
                            "derived_from": row["derived_from"],
                            "time_basis": row["time_basis"] or (
                                "instant" if row["t_start_ns"] is not None else "unknown"),
                            "wall_start": row["wall_start"],
                            "wall_end": row["wall_end"],
                        }
                    )
                if truncated:
                    break
            return {
                "events": result,
                "truncated": truncated,
                "unavailable": skipped,
                "coverage": "Deterministic bounded event projection with represented-file freshness checks; known workbook dependencies are revalidated; unavailable profiles remain unknown. Floating and date-only calendar/capture times are wall values (time_basis, wall_start/wall_end) without a UTC instant and are omitted by start/end filters; unresolved zones remain unknown; not proof of absence, totals or complete coverage.",
            }

    def profile_events(
        self,
        source_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        group_by: str = "weekday",
        event_kind: str | None = None,
        owner_only: bool = False,
        limit: int = 100,
    ):
        """Return a closed, bounded profile over the readable event ledger.

        This is descriptive support for pattern questions, not a behavioral
        model: groups are counters over indexed events only and cannot prove
        absence, recurrence, identity or complete totals.
        """
        if type(limit) is not int or not 1 <= limit <= 500:
            raise FileMemError("Event profile limit must be 1–500.")
        if group_by not in ("weekday", "hour", "kind", "path", "place"):
            raise FileMemError("Unsupported event profile group_by.", "invalid_input", 2)
        if event_kind is not None and (
            not isinstance(event_kind, str) or not event_kind or len(event_kind) > 40
        ):
            raise FileMemError("Event profile event_kind must be a short string.", "invalid_input", 2)
        if type(owner_only) is not bool:
            raise FileMemError("Event profile owner_only must be true or false.", "invalid_input", 2)
        owner_only = owner_only and self._entity_guard_enabled()
        start_ns = end_ns = None
        if start is not None:
            start_ns = iso_to_ns(start)
            if start_ns is None:
                raise FileMemError("Event profile start must be an ISO-8601 timestamp.", "invalid_input", 2)
        if end is not None:
            end_ns = iso_to_ns(end)
            if end_ns is None:
                raise FileMemError("Event profile end must be an ISO-8601 timestamp.", "invalid_input", 2)
        with self.lock:
            owner = self.store.settings().get("identity.owner") or ""
            owner_key = owner.strip().lower() if isinstance(owner, str) else ""
            if owner_only and not owner_key:
                raise FileMemError(
                    "Configure identity.owner before using the owner_only event guard.",
                    "invalid_input",
                    2,
                )
            selected = [self._source(source_id)] if source_id else self.sources()
            groups: dict[str, dict] = {}
            considered = unavailable = unknown_time = eligible = 0
            owner_subject_excluded = 0
            exhausted = False
            validated = {}
            for source in selected:
                query = (
                    "SELECT catalog_id, fidelity, path, kind, t_start_ns, locator, place, actors, "
                    "producer, subject_entity FROM events "
                    "WHERE source_id=?"
                )
                args: list = [source["id"]]
                if start_ns is not None:
                    query += " AND t_start_ns >= ?"
                    args.append(start_ns)
                if end_ns is not None:
                    query += " AND t_start_ns <= ?"
                    args.append(end_ns)
                if event_kind is not None:
                    query += " AND kind = ?"
                    args.append(event_kind)
                query += " ORDER BY " + EVENT_SCAN_ORDER + " LIMIT 5001"
                for position, row in enumerate(self.store.db.execute(query, args)):
                    if position == 5000:
                        exhausted = True
                        break
                    if considered >= MAX_AGGREGATE_ROWS:
                        exhausted = True
                        break
                    considered += 1
                    path = Path(row["path"])
                    if not self._event_source_current(row, source, validated):
                        unavailable += 1
                        continue
                    if owner_only:
                        # A file-level mention or a participant/attendee list
                        # does not attribute this particular event to its owner.
                        attributed = (
                            row["producer"] in {"builtin.chat.regex", "builtin.csv.event"}
                            and isinstance(row["subject_entity"], str)
                            and row["subject_entity"].casefold() == owner_key.casefold()
                        )
                        if not attributed:
                            owner_subject_excluded += 1
                            continue
                    eligible += 1
                    stamp = row["t_start_ns"]
                    if group_by == "kind":
                        key = row["kind"] or "(unknown)"
                    elif group_by == "path":
                        key = path.relative_to(Path(source["root"])).as_posix()
                    elif group_by == "place":
                        key = row["place"] or "(unknown)"
                    elif stamp is None:
                        key = "unknown"
                        unknown_time += 1
                    else:
                        try:
                            moment = datetime.fromtimestamp(stamp / 1_000_000_000, timezone.utc)
                        except (OverflowError, OSError, ValueError):
                            key = "unknown"
                            unknown_time += 1
                        else:
                            key = (moment.weekday() + 1) if group_by == "weekday" else moment.hour
                    bucket = groups.setdefault(
                        str(key), {"group": key, "count": 0, "sample_paths": []}
                    )
                    bucket["count"] += 1
                    rel = path.relative_to(Path(source["root"])).as_posix()
                    if rel not in bucket["sample_paths"] and len(bucket["sample_paths"]) < 3:
                        bucket["sample_paths"].append(rel)
                if exhausted:
                    break
            values = sorted(groups.values(), key=lambda item: (-item["count"], str(item["group"])))
            truncated = exhausted or len(values) > limit
            values = values[:limit]
            for item in values:
                item["support"] = item["count"]
                item["other_group_count"] = max(0, eligible - item["support"])
                item["counterexamples"] = None
                item["counterexamples_status"] = "not_semantically_verified"
                item["share"] = (item["support"] / eligible) if eligible else None
            return {
                "groups": values,
                "group_by": group_by,
                "event_kind": event_kind,
                "owner": owner_key or None,
                "owner_only": owner_only,
                "manifest": {
                    "considered": considered,
                    "eligible": eligible,
                    "unavailable": unavailable,
                    "unknown_time": unknown_time,
                    "owner_subject_excluded": owner_subject_excluded,
                },
                "truncated": truncated,
                "coverage": "Deterministic readable event-ledger counters only; weekday/hour use UTC and place is a literal parser-supplied value. With owner_only, only exact subject_entity matches from chat speakers or single-actor CSV rows are included; other formats and non-owner or unassigned rows are excluded and counted separately. This is not identity verification. other_group_count is not semantic counterevidence; zero-event exposure is not measured. Groups do not prove absence, recurrence or complete totals. Denied, represented-file-stale or unreadable rows are excluded and reported as unavailable; known workbook dependencies are revalidated; unavailable profiles remain unknown.",
            }

    def _event_exposure(self, source_id, start_ns, end_ns, group, event_kind, owner_only, owner_key):
        """Measure a weekday hypothesis over observed (actor, window) exposure.

        Exposure unit: one calendar date (UTC) of a weekday inside the explicit
        window whose ISO week has at least one eligible event in scope. Weeks
        with no eligible event at all are unobserved (unknown), never negative
        evidence; a date in an observed week with no matching event is a
        counterexample bound to the events that observed the week. Weekdays
        without any event still contribute zero-count exposure to the baseline.
        """
        source = self._source(source_id)
        validated = {}
        rows_by_date: dict = {}
        considered = 0
        query = (
            "SELECT catalog_id, fidelity, path, kind, t_start_ns, locator, producer, subject_entity "
            "FROM events WHERE source_id=? AND t_start_ns >= ? AND t_start_ns <= ? ORDER BY "
            + EVENT_SCAN_ORDER + " LIMIT 5001"
        )
        for position, row in enumerate(self.store.db.execute(query, [source["id"], start_ns, end_ns])):
            if position == 5000 or considered >= MAX_AGGREGATE_ROWS:
                return None, "scan_truncated"
            considered += 1
            if not self._event_source_current(row, source, validated):
                continue
            if owner_only and not (
                row["producer"] in {"builtin.chat.regex", "builtin.csv.event"}
                and isinstance(row["subject_entity"], str)
                and row["subject_entity"].casefold() == owner_key.casefold()
            ):
                continue
            try:
                day = datetime.fromtimestamp(row["t_start_ns"] / 1_000_000_000, timezone.utc).date()
            except (OverflowError, OSError, ValueError):
                continue
            rel = Path(row["path"]).relative_to(Path(source["root"])).as_posix()
            rows_by_date.setdefault(day, []).append({
                "catalog_id": row["catalog_id"], "path": rel, "locator": row["locator"],
                "kind": row["kind"],
            })
        first = datetime.fromtimestamp(start_ns / 1_000_000_000, timezone.utc).date()
        last = datetime.fromtimestamp(end_ns / 1_000_000_000, timezone.utc).date()
        if (last - first).days > 3660:
            return None, "window_too_long"
        observed_weeks = {d.isocalendar()[:2] for d in rows_by_date}
        window_weeks = set()
        units = {n: [] for n in range(1, 8)}
        for offset in range((last - first).days + 1):
            day = first + timedelta(days=offset)
            window_weeks.add(day.isocalendar()[:2])
            if day.isocalendar()[:2] in observed_weeks:
                units[day.isoweekday()].append(day)

        def matches(day):
            return [e for e in rows_by_date.get(day, []) if event_kind is None or e["kind"] == event_kind]

        target_n = int(group)
        week_evidence = {}
        for day, evidence in rows_by_date.items():
            week_evidence.setdefault(day.isocalendar()[:2], []).extend(evidence)
        support_days = [d for d in units[target_n] if matches(d)]
        counter = [
            {"date": d.isoformat(),
             "observed_week_evidence": sorted(
                 week_evidence[d.isocalendar()[:2]],
                 key=lambda e: (e["path"], e["locator"] or "", e["catalog_id"]))[:3]}
            for d in units[target_n] if not matches(d)
        ]
        rates = [sum(1 for d in units[n] if matches(d)) / len(units[n])
                 for n in range(1, 8) if n != target_n and units[n]]
        return {
            "support_days": len(support_days),
            "support_evidence": [matches(d)[0] | {"date": d.isoformat()} for d in support_days[:10]],
            "counterexamples": counter,
            "target_units": len(units[target_n]),
            "peer_units": sum(len(units[n]) for n in range(1, 8) if n != target_n),
            "peer_rates": rates,
            "observed_weeks": len(observed_weeks),
            "unobserved_weeks": len(window_weeks - observed_weeks),
        }, "measured_over_observed_exposure"

    def verify_event_pattern(
        self,
        source_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        group_by: str = "weekday",
        group: str = "",
        event_kind: str | None = None,
        owner_only: bool = False,
        min_support: int = 2,
        min_contrast: float = 1.5,
    ):
        """Test one closed event-group hypothesis against peer-group baseline."""
        if not isinstance(group, str) or not group or len(group) > 200:
            raise FileMemError("Event pattern group must be a non-empty string.", "invalid_input", 2)
        if type(min_support) is not int or not 1 <= min_support <= 10000:
            raise FileMemError("Event pattern min_support must be 1–10000.", "invalid_input", 2)
        if isinstance(min_contrast, bool) or not isinstance(min_contrast, (int, float)) or not 0 < min_contrast <= 100:
            raise FileMemError("Event pattern min_contrast must be between 0 and 100.", "invalid_input", 2)
        if group_by == "weekday":
            names = {name: str(number) for number, name in enumerate(
                ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"), 1)}
            names.update({name[:3]: number for name, number in list(names.items())})
            normalized = names.get(group.strip().casefold(), group.strip())
            if normalized not in {"1", "2", "3", "4", "5", "6", "7"}:
                raise FileMemError(
                    "With group_by=weekday, group must be a weekday number 1-7 (1=Monday ... 7=Sunday, "
                    "UTC) or a weekday name such as Monday; the activity or topic is selected with "
                    "event_kind/source reads, not group. Received " + json.dumps(group[:60]) + ".",
                    "invalid_input", 2)
            group = normalized
        elif group_by == "hour":
            if not re.fullmatch(r"[0-9]{1,2}", group.strip()) or not 0 <= int(group) <= 23:
                raise FileMemError(
                    "With group_by=hour, group must be an hour number 0-23 (UTC). Received "
                    + json.dumps(group[:60]) + ".", "invalid_input", 2)
            group = str(int(group))
        profile = self.profile_events(
            source_id=source_id,
            start=start,
            end=end,
            group_by=group_by,
            event_kind=event_kind,
            owner_only=owner_only,
            limit=500,
        )
        target = next((item for item in profile["groups"] if str(item["group"]) == group), None)
        peers = [item["count"] for item in profile["groups"] if str(item["group"]) != group]
        support = target["count"] if target else 0
        baseline = (sum(peers) / len(peers)) if peers else None
        contrast = (support / baseline) if baseline else None
        accepted = bool(
            not profile["truncated"]
            and target is not None
            and support >= min_support
            and contrast is not None
            and contrast >= min_contrast
        )
        measured, status = None, "not_semantically_verified"
        exposure = {"status": "unmeasured", "reason": "needs_weekday_group_and_explicit_window"}
        if group_by == "weekday" and start is not None and end is not None and group in "1234567" and len(group) == 1:
            with self.lock:
                owner = self.store.settings().get("identity.owner") or ""
                source = [self._source(source_id)] if source_id else self.sources()
                if len(source) == 1:
                    measured, status = self._event_exposure(
                        source[0]["id"], iso_to_ns(start), iso_to_ns(end), group, event_kind,
                        owner_only, owner.strip().lower() if isinstance(owner, str) else "")
                else:
                    exposure["reason"] = "single_source_required"
            if measured is None:
                status = "not_semantically_verified"
                exposure["reason"] = "exposure_not_measurable"
        habit = False
        if measured is not None:
            support = measured["support_days"]
            rates = measured["peer_rates"]
            baseline = (sum(rates) / len(rates)) if rates else None
            rate = support / measured["target_units"] if measured["target_units"] else None
            contrast = (rate / baseline) if baseline and rate is not None else None
            accepted = bool(
                measured["target_units"] > 0
                and support >= min_support
                and rates
                and (contrast >= min_contrast if contrast is not None else baseline == 0 and rate > 0)
            )
            # A habit claim about the owner needs the actor guard, a measured
            # denominator and a passing contrast; never a mention or pet event.
            habit = bool(accepted and owner_only)
            exposure = {k: measured[k] for k in (
                "target_units", "peer_units", "observed_weeks", "unobserved_weeks")}
            exposure["window"] = {"start": start, "end": end}
            exposure["unit"] = "utc_date_in_observed_iso_week"
            counterexamples = measured["counterexamples"]
            extra = {"support_evidence": measured["support_evidence"]}
            peers_count = len(rates)
        else:
            counterexamples, extra, peers_count = None, {}, len(peers)
        return {
            "group": group,
            "group_by": group_by,
            "event_kind": event_kind,
            "support": support,
            "other_group_count": max(0, profile["manifest"]["eligible"] - support),
            "counterexamples": counterexamples,
            "counterexamples_status": status,
            "exposure": exposure,
            "habit_supported": habit,
            **extra,
            "peer_groups": peers_count,
            "peer_mean_support": baseline,
            "contrast": contrast,
            "thresholds": {"min_support": min_support, "min_contrast": min_contrast},
            "accepted": accepted,
            "profile": profile,
            "coverage": "Closed deterministic hypothesis check over readable event-ledger groups; other_group_count is a comparison count, not counterevidence. With a weekday group and explicit start/end, counterexamples are observed-exposure dates (a date in a week that has in-scope events but no matching event) and peer baselines include zero-event weekdays; unobserved weeks stay unknown. Otherwise no counterexamples or zero-event exposure are derived and habit_supported is false. Accepted means only thresholded contrast in this bounded local-index window, not recurrence, causality or absence.",
        }
