"""Source-asserted entities and bounded aggregates."""

import json
import os
from pathlib import Path
from filemem.errors import FileMemError
from filemem.app.limits import (
    CHAT_MESSAGE_LINE,
    MAX_AGGREGATE_ROWS,
)
from filemem.app.support import digest


class EntityUseCases:
    """Source-asserted entities and bounded aggregates."""

    def _rebuild_entities(self, source_id):
        """Derive one source's deterministic entity registry from published state.

        Deterministic only: email addresses already emitted by the isolated EML
        and ICS parsers. No model is involved, no new authority is exercised and
        no file body is read here. Ego anchoring is applied at read time from the
        configured ``identity.owner``, so a settings change needs no reindex.
        """
        rows = []
        with self.store.db:
            self.store.db.execute("DELETE FROM entities WHERE source_id=?", (source_id,))
            for row in self.store.db.execute(
                "SELECT d.id, d.path, ed.payload, et.extractor AS extractor "
                "FROM extraction_details ed JOIN documents d ON d.id=ed.document_id "
                "LEFT JOIN extracted_text et ON et.document_id=d.id WHERE d.source_id=?",
                (source_id,),
            ):
                try:
                    annotations = json.loads(row["payload"]).get("annotations", [])
                except (TypeError, ValueError):
                    continue
                producer = row["extractor"] or "unknown"
                for ordinal, annotation in enumerate(annotations):
                    if (
                        not isinstance(annotation, dict)
                        or annotation.get("kind") != "entity"
                    ):
                        continue
                    value = annotation.get("address")
                    if not isinstance(value, str) or not value.strip():
                        continue
                    value = value.strip().lower()
                    locus = annotation.get("locator")
                    rows.append(
                        (
                            digest(
                                f"entity:{source_id}\0{row['path']}\0{value}\0{locus}\0{ordinal}"
                            ),
                            source_id,
                            row["id"],
                            row["path"],
                            annotation.get("entity_kind") or "email",
                            value,
                            annotation.get("display"),
                            locus,
                            producer,
                        )
                    )
            if rows:
                self.store.db.executemany(
                    "INSERT INTO entities VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
                )

    def _entity_source_current(self, source, path, validated, catalog_id=None):
        if catalog_id is None:
            binding = self.store.db.execute(
                "SELECT id FROM documents WHERE source_id=? AND path=?",
                (source["id"], str(path)),
            ).fetchone()
            if binding is None:
                return False
            catalog_id = binding["id"]
        return self._event_source_current(
            {"path": str(path), "catalog_id": catalog_id, "fidelity": "R1"},
            source, validated,
        )

    def _entity_candidates(self, sources, validated):
        from filemem.knowledge.analysis import entities as entity_rules
        from filemem.knowledge.analysis.entities import (
            MAX_ENTITY_DOCUMENTS, MAX_ENTITY_MENTIONS, resolve_candidates,
        )
        from filemem.ingestion.portable.adapter import _has_coverage_warning

        mentions, inputs, signals = [], [], []
        unavailable, scanned, truncated = 0, 0, False
        text_unscanned, text_total = 0, 0
        for source in sources:
            rows = self.store.db.execute(
                "SELECT d.id,d.path,d.version,ed.payload,t.extractor,t.extractor_version,f.status,"
                "length(t.text) AS text_length,"
                "CASE WHEN length(t.text)<=? THEN t.text END AS text "
                "FROM documents d LEFT JOIN extraction_details ed ON ed.document_id=d.id "
                "LEFT JOIN extracted_text t ON t.document_id=d.id "
                "LEFT JOIN file_catalog f ON f.id=d.id AND f.source_id=d.source_id AND f.path=d.path "
                "WHERE d.source_id=? ORDER BY d.path LIMIT ?",
                (entity_rules.MAX_ENTITY_TEXT_CHARS, source["id"], MAX_ENTITY_DOCUMENTS + 1),
            )
            for row in rows:
                if scanned >= MAX_ENTITY_DOCUMENTS:
                    truncated = True
                    break
                scanned += 1
                path = Path(row["path"])
                if not self._entity_source_current(source, path, validated, row["id"]):
                    unavailable += 1
                    continue
                ref = {"source_id": source["id"], "document_id": row["id"],
                       "version": row["version"],
                       "path": path.relative_to(Path(source["root"])).as_posix(),
                       "producer": f"{row['extractor'] or 'unknown'}@{row['extractor_version'] or 'unknown'}"}
                inputs.append(ref)
                try:
                    details = json.loads(row["payload"])
                    annotations = details["annotations"]
                    if not isinstance(annotations, list):
                        raise ValueError("Invalid annotations")
                    warnings = details.get("warnings", [])
                    if not isinstance(warnings, list) or any(not isinstance(item, str) for item in warnings):
                        raise ValueError("Invalid extraction coverage")
                    # These exact notices do not limit parsed header/attendee roles.
                    warnings = [item for item in warnings if item not in {
                        "Creation time is unavailable on this filesystem; ctime was not mislabeled as creation time.",
                        "Calendar fields and explicit time context only; supported IANA zones and bounded DAILY/WEEKLY recurrence are resolved later by the application. Custom VTIMEZONE definitions, alarms, attachments and embedded objects are not evaluated.",
                        "Calendar fields and explicit time context only; supported IANA zones and bounded DAILY/WEEKLY recurrence are resolved later by the application. VTIMEZONE observances are retained as data for the application; alarms, attachments and embedded objects are not evaluated.",
                    }]
                    if (_has_coverage_warning(tuple(warnings))
                            or (path.suffix.casefold() in {".eml", ".ics"} and row["status"] != "ready")):
                        raise ValueError("Incomplete extraction")
                except (TypeError, ValueError, AttributeError, KeyError):
                    unavailable += 1
                    continue
                for annotation in annotations:
                    if (isinstance(annotation, dict) and annotation.get("kind") == "entity_coverage"
                            and annotation.get("complete") is False):
                        truncated = True
                        continue
                    if not isinstance(annotation, dict) or annotation.get("kind") != "entity":
                        continue
                    if len(mentions) >= MAX_ENTITY_MENTIONS:
                        truncated = True
                        break
                    mentions.append({**ref, "address": annotation.get("address"),
                                     "display": annotation.get("display"),
                                     "role": annotation.get("role"),
                                     "locator": annotation.get("locator")})
                if truncated:
                    break
                # Declared ego/pet text signals from this current document only.
                senders = {entity_rules.normalized(item.get("address")) for item in annotations
                           if isinstance(item, dict) and item.get("kind") == "entity"
                           and item.get("role") == "from"}
                if row["text_length"]:
                    text_total += row["text_length"]
                    if row["text"] is None or text_total > entity_rules.MAX_ENTITY_TEXT_TOTAL:
                        text_unscanned += 1
                    else:
                        signals.extend(entity_rules.text_signals(
                            ref, row["text"], chat_pattern=CHAT_MESSAGE_LINE,
                            sent_by=next(iter(senders)) if len(senders) == 1 else None,
                        )["signals"])
            if truncated:
                break
        report = resolve_candidates(mentions, inputs, complete=not unavailable,
                                    unavailable=unavailable, truncated=truncated)
        report["coverage"]["text_unscanned"] = text_unscanned
        ego = entity_rules.resolve_ego(
            report, signals, complete=report["coverage"]["complete"] and not text_unscanned)
        report["ego"] = ego
        subject_rows, subject_unavailable, subject_truncated = [], 0, False
        for source in sources:
            for row in self.store.db.execute(
                "SELECT catalog_id,path,kind,locator,producer,subject_entity FROM events "
                "WHERE source_id=? AND subject_entity IS NOT NULL ORDER BY path,locator LIMIT ?",
                (source["id"], MAX_ENTITY_MENTIONS + 1),
            ):
                if len(subject_rows) >= MAX_ENTITY_MENTIONS:
                    subject_truncated = True
                    break
                path = Path(row["path"])
                if not self._entity_source_current(source, path, validated, row["catalog_id"]):
                    subject_unavailable += 1
                    continue
                subject_rows.append({
                    "subject": row["subject_entity"], "source_id": source["id"],
                    "document_id": row["catalog_id"], "kind": row["kind"],
                    "path": path.relative_to(Path(source["root"])).as_posix(),
                    "locator": row["locator"], "producer": row["producer"],
                })
            if subject_truncated:
                break
        report["subjects"] = entity_rules.classify_subjects(
            subject_rows, ego, [item for item in signals if item["family"] == "pet"],
            entity_rules.known_people(report, signals), complete=ego["complete"],
            unavailable=subject_unavailable, truncated=subject_truncated,
        )
        return report

    def entities(
        self,
        source_id: str | None = None,
        kind: str | None = None,
        owner_only: bool = False,
        limit: int = 50,
    ):
        """Read-only deterministic entity registry; not proof of identity or totals.

        ``owner`` is a configured string comparison against ``identity.owner``,
        not verification. ``owner_only`` filters matching mentions; it does not
        establish event ownership or semantic subject attribution.
        """
        if type(limit) is not int or not 1 <= limit <= 500:
            raise FileMemError("Entity limit must be 1–500.")
        if kind is not None and (
            not isinstance(kind, str) or not kind or len(kind) > 40
        ):
            raise FileMemError("Entity kind must be a short string.", "invalid_input", 2)
        owner_only = bool(owner_only) and self._entity_guard_enabled()
        with self.lock:
            metadata_validated = {}
            owner = self.store.settings().get("identity.owner") or ""
            owner_key = owner.strip().lower() if isinstance(owner, str) else ""
            selected = [self._source(source_id)] if source_id else self.sources()
            result, skipped, truncated = [], 0, False
            for source in selected:
                query = (
                    "SELECT catalog_id, path, kind, value, display, locus, producer "
                    "FROM entities WHERE source_id=?"
                )
                args: list = [source["id"]]
                if kind is not None:
                    query += " AND kind=?"
                    args.append(kind)
                query += " ORDER BY value, path, locus LIMIT 5000"
                for row in self.store.db.execute(query, args):
                    path = Path(row["path"])
                    if not self._entity_source_current(
                        source, path, metadata_validated, row["catalog_id"]
                    ):
                        skipped += 1
                        continue
                    is_owner = bool(owner_key) and row["value"] == owner_key
                    if owner_only and not is_owner:
                        continue
                    if len(result) >= limit:
                        truncated = True
                        break
                    result.append(
                        {
                            "source_id": source["id"],
                            "path": path.relative_to(Path(source["root"])).as_posix(),
                            "kind": row["kind"],
                            "value": row["value"],
                            "display": row["display"],
                            "locator": row["locus"],
                            "producer": row["producer"],
                            "owner": is_owner,
                        }
                    )
                if truncated:
                    break
            return {
                "entities": result,
                "identity_candidates": self._entity_candidates(selected, metadata_validated),
                "owner": owner_key or None,
                "truncated": truncated,
                "unavailable": skipped,
                "coverage": "Deterministic entity mentions only; not proof of identity, totals or complete coverage. Owner matching is a configured string comparison, not verification.",
            }

    def aggregate(
        self,
        source_id: str | None = None,
        group_by: str = "extension",
        metric: str = "count",
        limit: int = 100,
    ):
        """Deterministic bounded aggregation over the local catalog and event map.

        No model, no caller SQL and no unrestricted compute: a fixed closed set of
        group-by and metric choices is evaluated in-process. Counts cover
        live-valid permitted rows only and are never a proof of complete totals or
        absence; denied, stale or unreadable rows are excluded and reported.
        """
        if type(limit) is not int or not 1 <= limit <= 500:
            raise FileMemError("Aggregate limit must be 1–500.")
        if group_by not in ("extension", "status", "level", "event_kind"):
            raise FileMemError("Unsupported aggregate group_by.", "invalid_input", 2)
        if metric not in ("count", "size_bytes"):
            raise FileMemError("Unsupported aggregate metric.", "invalid_input", 2)
        if metric == "size_bytes" and group_by == "event_kind":
            raise FileMemError(
                "size_bytes applies to file groups only.", "invalid_input", 2
            )
        with self.lock:
            metadata_validated = {}
            selected = [self._source(source_id)] if source_id else self.sources()
            groups: dict = {}
            considered = unavailable = 0
            exhausted = False
            for source in selected:
                if group_by == "event_kind":
                    rows = self.store.db.execute(
                        "SELECT path, kind FROM events WHERE source_id=?",
                        (source["id"],),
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
                    if group_by == "event_kind":
                        key = row["kind"]
                        bucket = groups.setdefault(
                            key, {"group": key, "count": 0}
                        )
                        bucket["count"] += 1
                        continue
                    metadata = json.loads(row["metadata"])
                    if group_by == "extension":
                        key = metadata.get("extension") or "(none)"
                    elif group_by == "status":
                        key = row["status"]
                    else:
                        level = metadata.get("level")
                        key = str(level) if level is not None else "(unknown)"
                    bucket = groups.setdefault(
                        key, {"group": key, "count": 0, "size_bytes": 0}
                    )
                    bucket["count"] += 1
                    bucket["size_bytes"] += int(metadata.get("size_bytes") or 0)
                if exhausted:
                    break
            values = sorted(groups.values(), key=lambda item: str(item["group"]))
            truncated = exhausted
            if len(values) > limit:
                truncated = True
                values = values[:limit]
            if metric != "size_bytes":
                for item in values:
                    item.pop("size_bytes", None)
            return {
                "groups": values,
                "group_by": group_by,
                "metric": metric,
                "manifest": {"considered": considered, "unavailable": unavailable},
                "truncated": truncated,
                "coverage": "Counts over live-valid permitted rows in the local index only; not proof of complete totals or absence. Denied, stale or unreadable rows are excluded and reported as unavailable.",
            }
