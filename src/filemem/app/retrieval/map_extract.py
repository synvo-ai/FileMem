"""Per-member extraction over a collected evidence set."""

import json
import re
from pathlib import Path
from filemem.errors import FileMemError
from filemem.harness.contracts import SET_PROJECTION_FIELDS
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.app.limits import (
    MAP_DATE,
    MAP_EMAIL,
    MAP_LABELED_NUMBER,
    MAP_NUMERIC,
)
from filemem.app.derived.calendar_events import event_time_ns, timestamp
from filemem.app.retrieval.map_reduce import filter_reduce_project


class MapExtractUseCases:
    """Per-member extraction over a collected evidence set."""

    def map_extract(
        self,
        set_id: str,
        fields: list[str],
        limit: int = 200,
        reduce: str | None = None,
        labels: list[str] | None = None,
        offset: int = 0,
        where: list[dict] | None = None,
        reduce_label: str | None = None,
        group_by: dict | None = None,
    ):
        """Project a persisted evidence set into a closed typed metadata schema.

        This bounded ``map_extract`` maps catalog/event metadata and
        selected text/native projections, never invokes a model and never
        evaluates caller code. A content projection is complete only when the
        persisted set replays exhaustively and every projected file remains
        live-valid within the requested page bound.
        """
        if group_by is not None:
            from filemem.knowledge.analysis.grouped_sets import validate_group, group_projection
            validate_group(group_by, fields, labels)
            operation = "count" if reduce is None else reduce
            if not isinstance(operation, str) or operation not in {"count", "sum", "mean", "min", "max"}:
                raise FileMemError("Unsupported grouped reduction.", "invalid_input", 2)
            numeric_label = reduce_label or (labels[0] if labels and len(labels)==1 else None)
            if operation != "count" and ("label_values" not in fields or numeric_label not in (labels or [])):
                raise FileMemError("Grouped arithmetic requires an explicit exact numeric reduce_label.", "invalid_input", 2)
            projected = self.map_extract(set_id, fields, limit=limit, labels=labels, offset=offset, where=where)
            projected["grouping"] = group_projection(projected, group_by, operation, numeric_label, MAP_LABELED_NUMBER)
            projected["complete"] = bool(projected["complete"] and projected["grouping"]["complete"])
            projected["coverage_receipt"]["complete"] = projected["complete"]
            projected["coverage_receipt"]["grouping_complete"] = projected["grouping"]["complete"]
            projected["group_by"] = group_by
            projected["group_reduce"] = operation
            projected["reduce_label"] = numeric_label
            # A grouped result cannot borrow the ungrouped aggregate contract.
            projected["certificate"].update(grouping_support="record_computation_only", complete=projected["complete"])
            return projected
        if (
            not isinstance(set_id, str)
            or not re.fullmatch(r"[0-9a-f]+", set_id)
            or not isinstance(fields, list)
            or not 1 <= len(fields) <= 16
            or len(set(fields)) != len(fields)
            or any(field not in SET_PROJECTION_FIELDS for field in fields)
        ):
            raise FileMemError(
                "map_extract requires a set_id and 1–16 fields from the closed metadata schema.",
                "invalid_input",
                2,
            )
        if type(limit) is not int or not 1 <= limit <= 200:
            raise FileMemError("map_extract limit must be 1–200.", "invalid_input", 2)
        if type(offset) is not int or not 0 <= offset <= 10000:
            raise FileMemError("map_extract offset must be 0–10000.", "invalid_input", 2)
        if reduce is not None and offset:
            raise FileMemError("Paged reductions are not supported; project numeric values across the complete set.", "invalid_input", 2)
        if reduce not in (None, "count", "sum", "mean", "min", "max"):
            raise FileMemError("map_extract reduce must be count, sum, mean, min or max.", "invalid_input", 2)
        def predicate_labels(item):
            if not isinstance(item, dict) or ("label" in item) == ("labels" in item):
                return None
            if "label" in item:
                value = item.get("label")
                return [value] if isinstance(value, str) and value.strip() else None
            values = item.get("labels")
            if (
                not isinstance(values, list)
                or not 1 <= len(values) <= 8
                or any(not isinstance(value, str) or not value.strip() or len(value) > 80 for value in values)
                or len(set(values)) != len(values)
            ):
                return None
            return values

        if where is not None and (
            not isinstance(where, list)
            or not 1 <= len(where) <= 8
            or any(
                not isinstance(item, dict)
                or set(item) - {"field", "label", "labels", "operator", "value"}
                or not {"field", "operator", "value"} <= set(item)
                or predicate_labels(item) is None
                or item.get("field") != "label_values"
                or item.get("operator") not in {
                    "equals", "contains", "date_after", "date_on_or_after",
                    "date_before", "date_on_or_before",
                }
                or not isinstance(item.get("value"), str)
                or not item.get("value", "").strip()
                or len(item.get("value", "")) > 120
                or (
                    isinstance(item.get("operator"), str)
                    and item["operator"].startswith("date_")
                    and not re.fullmatch(r"\d{4}", item.get("value", ""))
                    and event_time_ns(item.get("value")) is None
                )
                for item in where
            )
        ):
            raise FileMemError(
                "map_extract where accepts 1–8 exact-label predicates over label_values.",
                "invalid_input",
                2,
            )
        if where and (
            "label_values" not in fields
            or not labels
            or any(label not in labels for item in where for label in predicate_labels(item))
        ):
            raise FileMemError(
                "Every map_extract predicate needs label_values and its exact label(s) in labels.",
                "invalid_input",
                2,
            )
        reduction_fields = [
            field for field in ("numeric_values", "label_values") if field in fields
        ]
        if reduce is not None and reduce != "count" and len(reduction_fields) != 1:
            raise FileMemError(
                "map_extract reduction requires exactly one of numeric_values or label_values.",
                "invalid_input",
                2,
            )
        if labels is not None and (
            not isinstance(labels, list)
            or not 1 <= len(labels) <= 16
            or len(set(labels)) != len(labels)
            or any(not isinstance(label, str) or not label.strip() or len(label) > 80 for label in labels)
        ):
            raise FileMemError("map_extract labels must be 1–16 unique short strings.", "invalid_input", 2)
        if "label_values" in fields and not labels:
            raise FileMemError(
                "label_values requires an explicit labels allowlist.", "invalid_input", 2
            )
        if reduce_label is not None and (
                not isinstance(reduce_label, str) or not labels or reduce_label not in labels
                or reduce not in ("sum", "mean", "min", "max") or "label_values" not in reduction_fields):
            raise FileMemError("reduce_label must select an allowlisted numeric reduction label.", "invalid_input", 2)
        if (reduce not in (None, "count") and "label_values" in reduction_fields
                and len(labels or []) != 1 and reduce_label is None):
            raise FileMemError(
                "A label_values reduction requires exactly one exact label.",
                "invalid_input",
                2,
            )
        label_keys = {label.casefold().strip(): label for label in (labels or [])}
        collected = self.collect(set_id=set_id, limit=limit, offset=offset)
        rows = []
        content_complete = True
        native_unit_truncated = False
        unit_lineage = []
        with self.lock:
            entity_validated = {}
            for member in collected["members"]:
                row = {field: member.get(field) for field in fields}
                for projected_field in set(fields) & {
                    "native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows",
                    "audio_regions", "video_tracks", "numeric_values",
                    "email_values", "date_values", "label_values",
                }:
                    row[projected_field] = []
                content_fields = {
                    field for field in ("numeric_values", "email_values", "date_values")
                    if field in fields
                }
                if member.get("kind") == "file" and "entity_values" in fields:
                    source = self._source(member["source_id"])
                    absolute_path = str(Path(source["root"]) / member["path"])
                    if not self._entity_source_current(source, absolute_path, entity_validated):
                        raise FileMemError(
                            "Entity source changed or is unavailable; collect again.",
                            "stale_evidence", 4,
                        )
                    entity_rows = self.store.db.execute(
                        "SELECT kind, value, display, locus, producer FROM entities "
                        "WHERE source_id=? AND path=? ORDER BY value, locus",
                        (member["source_id"], absolute_path),
                    ).fetchall()
                    row["entity_values"] = [
                        {
                            "kind": item["kind"],
                            "value": item["value"],
                            "display": item["display"],
                            "locator": item["locus"],
                            "producer": item["producer"],
                        }
                        for item in entity_rows
                    ]
                if member.get("kind") == "file" and set(fields) & {
                    "native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows",
                    "audio_regions", "video_tracks", "numeric_values",
                    "email_values", "date_values", "label_values",
                }:
                    source = self._source(member["source_id"])
                    absolute_path = str(Path(source["root"]) / member["path"])
                    live_info = safe_stat(Path(absolute_path))
                    catalog = self.store.db.execute(
                        "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                        (member["source_id"], absolute_path),
                    ).fetchone()
                    try:
                        live_valid = bool(
                            self._allowed(Path(absolute_path), source)
                            and live_info is not None
                            and catalog is not None
                            and tuple(json.loads(catalog["metadata"])["signature"])
                            == identity(live_info)
                        )
                    except (KeyError, TypeError, ValueError):
                        live_valid = False
                    if not live_valid:
                        content_complete = False
                        rows.append(row)
                        continue
                if ({"native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows", "audio_regions", "video_tracks", "numeric_values", "email_values", "date_values", "label_values"} & set(fields)) and member.get("kind") == "file":
                    source = self._source(member["source_id"])
                    absolute_path = str(Path(source["root"]) / member["path"])
                    live_info = safe_stat(Path(absolute_path))
                    catalog = self.store.db.execute(
                        "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                        (member["source_id"], absolute_path),
                    ).fetchone()
                    try:
                        live_valid = bool(
                            self._allowed(Path(absolute_path), source)
                            and live_info is not None
                            and catalog is not None
                            and tuple(json.loads(catalog["metadata"])["signature"])
                            == identity(live_info)
                        )
                    except (KeyError, TypeError, ValueError):
                        live_valid = False
                    unit_rows = (
                        self.store.db.execute(
                            "SELECT eu.id, eu.version, eu.locator_kind, eu.locator, "
                            "eu.fields, eu.extractor, eu.extractor_version, eu.text "
                            "FROM evidence_units eu JOIN documents d ON d.id=eu.document_id "
                            "WHERE d.source_id=? AND d.path=? ORDER BY eu.ordinal LIMIT 256",
                            (member["source_id"], absolute_path),
                        ).fetchall()
                        if live_valid
                        else []
                    )
                    requires_units = bool(
                        {"native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows"}
                        & set(fields)
                    )
                    if not unit_rows and requires_units:
                        content_complete = False
                    if len(unit_rows) >= 256 and requires_units:
                        native_unit_truncated = True
                        content_complete = False
                    if not live_valid:
                        content_complete = False
                    if "native_fields" in fields:
                        row["native_fields"] = [
                        {
                            "unit_id": item["id"],
                            "version": item["version"],
                            "locator_kind": item["locator_kind"],
                            "locator": item["locator"],
                            "fields": json.loads(item["fields"]),
                            "extractor": item["extractor"],
                            "extractor_version": item["extractor_version"],
                        }
                            for item in unit_rows
                        ]
                    if not live_valid:
                        row["native_fields"] = []
                    if {"presentation_fields", "audio_regions", "video_tracks"} & set(fields):
                        presentation_values = []
                        annotation_row = self.store.db.execute(
                            "SELECT ed.payload FROM extraction_details ed "
                            "JOIN documents d ON d.id=ed.document_id "
                            "WHERE d.source_id=? AND d.path=?",
                            (member["source_id"], absolute_path),
                        ).fetchone()
                        annotations = []
                        if annotation_row is not None:
                            try:
                                annotations = json.loads(annotation_row["payload"]).get("annotations", [])
                            except (TypeError, ValueError):
                                annotations = []
                        if "presentation_fields" in fields:
                            for unit in unit_rows:
                                try:
                                    unit_fields = json.loads(unit["fields"])
                                except (TypeError, ValueError):
                                    unit_fields = {}
                                if not isinstance(unit_fields, dict):
                                    continue
                                locator = unit["locator"]
                                producer = unit["extractor"]
                                if "slide_count" in unit_fields and not any(
                                    item["field"] == "slide_count" for item in presentation_values
                                ):
                                    presentation_values.append({
                                        "field": "slide_count",
                                        "value": unit_fields["slide_count"],
                                        "locator": locator,
                                        "producer": producer,
                                    })
                                typography = unit_fields.get("typography")
                                if isinstance(typography, dict) and isinstance(typography.get("font_families"), list):
                                    presentation_values.append({
                                        "field": "observed_fonts",
                                        "value": typography["font_families"],
                                        "locator": locator,
                                        "producer": producer,
                                    })
                                for field, key in (
                                    ("bold_counts", "bold_counts"),
                                    ("title_bold_counts", "title_bold_counts"),
                                ):
                                    counts = unit_fields.get(key)
                                    if isinstance(counts, dict) and all(
                                        type(counts.get(name)) is int and counts[name] >= 0
                                        for name in ("bold", "regular", "unknown")
                                    ):
                                        presentation_values.append({
                                            "field": field,
                                            "value": counts,
                                            "locator": locator,
                                            "producer": producer,
                                        })
                                if "transitions" in unit_fields:
                                    presentation_values.append({
                                        "field": "slide_transitions",
                                        "value": unit_fields["transitions"],
                                        "locator": locator,
                                        "producer": producer,
                                    })
                            # Some native extraction paths persist a compact
                            # presentation summary as an annotation rather than
                            # per-slide evidence-unit fields. Preserve its
                            # observed style facts in the same closed projection.
                            summary = next((
                                item for item in annotations
                                if isinstance(item, dict)
                                and item.get("kind") == "presentation_summary"
                                and type(item.get("slide_count")) is int
                            ), None)
                            if summary is not None:
                                if not any(
                                    item["field"] == "slide_count"
                                    for item in presentation_values
                                ):
                                    presentation_values.append({
                                        "field": "slide_count",
                                        "value": summary["slide_count"],
                                        "locator": summary.get("locator") or "presentation:summary",
                                        "producer": "builtin.pptx",
                                    })
                                for annotation_key, field in (
                                    ("observed_fonts", "observed_fonts"),
                                    ("explicit_bold", "explicit_bold_counts"),
                                    ("title_placeholder_bold", "title_bold_counts"),
                                    ("slide_transitions", "slide_transitions"),
                                ):
                                    value = summary.get(annotation_key)
                                    if isinstance(value, str) and value.strip() and not any(
                                        item["field"] == field for item in presentation_values
                                    ):
                                        presentation_values.append({
                                            "field": field,
                                            "value": value,
                                            "locator": summary.get("locator") or "presentation:summary",
                                            "producer": "builtin.pptx",
                                        })
                            row["presentation_fields"] = presentation_values
                            if not presentation_values:
                                content_complete = False
                        if "audio_regions" in fields:
                            regions = []
                            for annotation in annotations:
                                if not isinstance(annotation, dict) or annotation.get("kind") != "audio_processing":
                                    continue
                                vad = annotation.get("vad") or {}
                                sample_rate = vad.get("sample_rate")
                                if type(sample_rate) is not int or sample_rate <= 0:
                                    continue
                                for start_sample, end_sample in vad.get("regions", []):
                                    if type(start_sample) is not int or type(end_sample) is not int:
                                        continue
                                    regions.append({
                                        "start_sample": start_sample,
                                        "end_sample": end_sample,
                                        "start_seconds": start_sample / sample_rate,
                                        "end_seconds": end_sample / sample_rate,
                                        "sample_rate": sample_rate,
                                        "locator": f"time:{start_sample / sample_rate:.3f}-{end_sample / sample_rate:.3f}s",
                                        "mode": annotation.get("mode"),
                                        "producer": "builtin.silero_asr",
                                    })
                            row["audio_regions"] = regions[:128]
                            if len(regions) > 128:
                                content_complete = False
                        if "video_tracks" in fields:
                            tracks = []
                            video_annotation = False
                            for annotation in annotations:
                                if not isinstance(annotation, dict) or annotation.get("kind") != "video_probe":
                                    continue
                                video_annotation = True
                                container = annotation.get("container")
                                for index, track in enumerate(annotation.get("tracks", []), 1):
                                    if not isinstance(track, dict):
                                        continue
                                    item = {
                                        "track": index,
                                        "type": track.get("type"),
                                        "codec": track.get("codec"),
                                        "language": track.get("language"),
                                        "width": track.get("width"),
                                        "height": track.get("height"),
                                        "rotation": track.get("rotation"),
                                        "channels": track.get("channels"),
                                        "sample_rate": track.get("sample_rate"),
                                        "duration_seconds": track.get("duration_seconds"),
                                        "locator": f"video:track:{index}",
                                        "container": container,
                                        "producer": "builtin.video",
                                    }
                                    tracks.append({key: value for key, value in item.items() if value is not None})
                            row["video_tracks"] = tracks[:256]
                            if not video_annotation or len(tracks) > 256:
                                content_complete = False
                    if not live_valid:
                        content_complete = False
                    if {"spreadsheet_values", "spreadsheet_rows"} & set(fields):
                        values = []
                        spreadsheet_truncated = False
                        cell_pattern = re.compile(r"^([A-Z]{1,4}[0-9]{1,7})=(.*)$")
                        seen_cells = set()
                        for item in unit_rows:
                            if item["extractor"] not in {"builtin.xlsx", "portable.xlsx"}:
                                continue
                            try:
                                unit_fields = json.loads(item["fields"] or "{}")
                            except (TypeError, ValueError):
                                unit_fields = {}
                            sheet_name = (
                                unit_fields.get("title")
                                if isinstance(unit_fields, dict)
                                and isinstance(unit_fields.get("title"), str)
                                else None
                            )
                            native_rows = (
                                unit_fields.get("rows")
                                if isinstance(unit_fields, dict)
                                else None
                            )
                            if isinstance(native_rows, list):
                                for native_row in native_rows:
                                    if not isinstance(native_row, list):
                                        continue
                                    for native_cell in native_row:
                                        if not isinstance(native_cell, dict):
                                            continue
                                        coordinate = native_cell.get("coordinate")
                                        if not isinstance(coordinate, str) or not re.fullmatch(
                                            r"[A-Z]{1,4}[0-9]{1,7}", coordinate
                                        ):
                                            continue
                                        cell_value = native_cell.get("value")
                                        formula = native_cell.get("formula")
                                        cached_value = native_cell.get("cached_value")
                                        if cell_value in (None, "") and not formula and cached_value in (None, ""):
                                            continue
                                        cell_identity = (sheet_name or item["locator"], coordinate)
                                        if cell_identity in seen_cells:
                                            continue
                                        if len(values) >= 512:
                                            spreadsheet_truncated = True
                                            break
                                        value_item = {
                                            "cell": coordinate,
                                            "value": cell_value,
                                            "locator": item["locator"],
                                            "unit_id": item["id"],
                                            "producer": item["extractor"],
                                        }
                                        if sheet_name:
                                            value_item["sheet"] = sheet_name
                                        if formula not in (None, ""):
                                            value_item["formula"] = formula
                                        if cached_value not in (None, ""):
                                            value_item["cached_value"] = cached_value
                                        values.append(value_item)
                                        seen_cells.add(cell_identity)
                                    if spreadsheet_truncated:
                                        break
                            if spreadsheet_truncated:
                                break
                            for cell in str(item["text"] or "").split("\t"):
                                match = cell_pattern.fullmatch(cell)
                                if match is None:
                                    continue
                                cell_identity = (sheet_name or item["locator"], match.group(1))
                                if cell_identity in seen_cells:
                                    continue
                                if len(values) >= 512:
                                    spreadsheet_truncated = True
                                    break
                                value_item = {
                                    "cell": match.group(1),
                                    "value": match.group(2),
                                    "locator": item["locator"],
                                    "unit_id": item["id"],
                                    "producer": item["extractor"],
                                }
                                if sheet_name:
                                    value_item["sheet"] = sheet_name
                                values.append(value_item)
                                seen_cells.add(cell_identity)
                            if spreadsheet_truncated:
                                break
                        if spreadsheet_truncated:
                            content_complete = False
                        if "spreadsheet_values" in fields:
                            row["spreadsheet_values"] = values
                        if "spreadsheet_rows" in fields:
                            grouped_rows = {}
                            for value_item in values:
                                match = re.fullmatch(
                                    r"([A-Z]{1,4})([0-9]{1,7})",
                                    value_item["cell"],
                                )
                                if match is None:
                                    continue
                                row_key = (
                                    value_item.get("sheet") or value_item.get("locator"),
                                    int(match.group(2)),
                                    value_item["unit_id"],
                                )
                                grouped = grouped_rows.get(row_key)
                                if grouped is None:
                                    grouped = {
                                        "sheet": value_item.get("sheet"),
                                        "row": int(match.group(2)),
                                        "cells": {},
                                        "unit_id": value_item["unit_id"],
                                        "producer": value_item["producer"],
                                        "locator": value_item["locator"],
                                    }
                                    grouped_rows[row_key] = grouped
                                cell = {
                                    "cell": value_item["cell"],
                                    "value": value_item.get("value"),
                                }
                                for name in ("formula", "cached_value"):
                                    if name in value_item:
                                        cell[name] = value_item[name]
                                grouped["cells"][match.group(1)] = cell
                            row["spreadsheet_rows"] = list(grouped_rows.values())
                        if (
                            Path(member.get("path") or "").suffix.casefold() == ".xlsx"
                            and not values
                        ):
                            # An empty projection cannot mean complete coverage
                            # when a workbook has no recognized cell units.
                            content_complete = False
                    unit_lineage.extend(
                        {
                            "unit_id": item["id"],
                            "source_id": member["source_id"],
                            "path": member["path"],
                            "version": item["version"],
                            "locator": item["locator"],
                        }
                        for item in unit_rows
                    )
                if ({"native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows", "audio_regions", "video_tracks", "numeric_values", "email_values", "date_values", "label_values"} & set(fields)) and member.get("kind") == "file":
                    source = self._source(member["source_id"])
                    absolute_path = str(Path(source["root"]) / member["path"])
                    live_info = safe_stat(Path(absolute_path))
                    catalog = self.store.db.execute(
                        "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                        (member["source_id"], absolute_path),
                    ).fetchone()
                    try:
                        live_valid = bool(
                            self._allowed(Path(absolute_path), source)
                            and live_info is not None
                            and catalog is not None
                            and tuple(json.loads(catalog["metadata"])["signature"])
                            == identity(live_info)
                        )
                    except (KeyError, TypeError, ValueError):
                        live_valid = False
                    if not live_valid:
                        content_complete = False
                        for field in set(fields) & {"native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows", "audio_regions", "video_tracks", "numeric_values", "email_values", "date_values", "label_values"}:
                            row[field] = []
                        continue
                    chunks_rows = self.store.db.execute(
                        "SELECT c.id AS chunk_id, c.text, c.locator, c.start_line, c.end_line, "
                        "d.id AS document_id, d.version AS document_version, d.path AS absolute_path "
                        "FROM chunks c "
                        "JOIN documents d ON d.id=c.document_id "
                        "WHERE d.source_id=? AND d.path=? "
                        "ORDER BY c.start_line, c.rowid LIMIT 4000",
                        (member["source_id"], absolute_path),
                    ).fetchall()
                    if len(chunks_rows) >= 4000:
                        content_complete = False
                    if not chunks_rows and content_fields:
                        content_complete = False
                        for field in content_fields:
                            row[field] = []
                    else:
                        values_by_field = {field: [] for field in content_fields}
                        for chunk in chunks_rows:
                            text = chunk["text"] or ""
                            locator = chunk["locator"] or f"line:{chunk['start_line']}-{chunk['end_line']}"
                            if "numeric_values" in content_fields:
                                for raw in MAP_NUMERIC.findall(text):
                                    normalized = raw.replace(",", "")
                                    unit = "%" if normalized.endswith("%") else None
                                    number = normalized[:-1] if unit else normalized
                                    value = float(number) if "." in number else int(number)
                                    values_by_field["numeric_values"].append({
                                        "raw": raw, "value": value, "unit": unit, "locator": locator,
                                    })
                                    if len(values_by_field["numeric_values"]) >= 256:
                                        break
                            if "email_values" in content_fields:
                                for raw in dict.fromkeys(MAP_EMAIL.findall(text)):
                                    values_by_field["email_values"].append({"value": raw.lower(), "raw": raw, "locator": locator})
                            if "date_values" in content_fields:
                                for match in MAP_DATE.finditer(text):
                                    raw = match.group(0)
                                    excerpt_start = max(0, match.start() - 150)
                                    excerpt_end = min(len(text), match.end() + 150)
                                    values_by_field["date_values"].append({
                                        "value": raw,
                                        "raw": raw,
                                        "locator": locator,
                                        "chunk_id": chunk["chunk_id"],
                                        "document_id": chunk["document_id"],
                                        "document_version": chunk["document_version"],
                                        "absolute_path": chunk["absolute_path"],
                                        "start_line": chunk["start_line"],
                                        "end_line": chunk["end_line"],
                                        "evidence_text": text[excerpt_start:excerpt_end],
                                    })
                            if any(len(values_by_field[field]) >= 256 for field in content_fields):
                                break
                        for field, values in values_by_field.items():
                            row[field] = values[:256]
                            if len(values) >= 256:
                                content_complete = False
                if "label_values" in fields and member.get("kind") == "file":
                    if not chunks_rows:
                        content_complete = False
                    else:
                        values = []
                        for chunk in chunks_rows:
                            locator = chunk["locator"] or f"line:{chunk['start_line']}-{chunk['end_line']}"
                            chunk_text = chunk["text"] or ""
                            lines = chunk_text.splitlines()
                            for line_index, line in enumerate(lines):
                                raw_value = ""
                                if ":" in line:
                                    raw_label, raw_value = line.split(":", 1)
                                elif "=" in line:
                                    raw_label, raw_value = line.split("=", 1)
                                else:
                                    raw_label = line
                                key = raw_label.strip().casefold()
                                if key not in label_keys:
                                    continue
                                value = raw_value.strip()
                                evidence_text = line
                                if not value:
                                    # Portable parsers commonly preserve a
                                    # two-column PDF/table row as a standalone
                                    # label followed by its value. Pair only
                                    # the next non-empty line, within this
                                    # chunk, and only when it is not itself a
                                    # label or another key/value row.
                                    for candidate in lines[line_index + 1:line_index + 4]:
                                        candidate = candidate.strip()
                                        if not candidate:
                                            continue
                                        candidate_key = candidate.casefold()
                                        if (
                                            candidate_key in label_keys
                                            or ":" in candidate
                                            or "=" in candidate
                                        ):
                                            break
                                        value = candidate
                                        evidence_text = f"{line}\n{candidate}"
                                        break
                                if value:
                                    values.append({
                                        "label": label_keys[key],
                                        "value": value,
                                        "locator": locator,
                                        "chunk_id": chunk["chunk_id"],
                                        "document_id": chunk["document_id"],
                                        "document_version": chunk["document_version"],
                                        "start_line": chunk["start_line"],
                                        "end_line": chunk["end_line"],
                                        "evidence_text": evidence_text,
                                    })
                                    if len(values) >= 256:
                                        break
                            if len(values) >= 256:
                                break
                        row["label_values"] = values
                        if len(values) >= 256:
                            content_complete = False
                if member.get("kind") != "file" and any(
                    field in fields for field in ("summary", "start", "end")
                ):
                    source = self._source(member["source_id"])
                    absolute_path = str(Path(source["root"]) / member["path"])
                    event = self.store.db.execute(
                        "SELECT summary, t_start_ns, t_end_ns FROM events "
                        "WHERE source_id=? AND path=? AND kind=? AND locator IS ? LIMIT 1",
                        (member["source_id"], absolute_path, member.get("kind"), member.get("locator")),
                    ).fetchone()
                    if event is None:
                        content_complete = False
                    else:
                        if "summary" in fields:
                            row["summary"] = event["summary"]
                        if "start" in fields:
                            row["start"] = timestamp(event["t_start_ns"])
                        if "end" in fields:
                            row["end"] = timestamp(event["t_end_ns"])
                rows.append(row)
            if rows and collected["members"] and not content_complete:
                # A stale/unavailable content dependency invalidates the whole
                # projection page, so do not return a shortened row sequence
                # that could be mistaken for the full set.
                for row in rows:
                    for field in set(fields) & {
                        "native_fields", "presentation_fields", "spreadsheet_values", "spreadsheet_rows",
                        "audio_regions", "video_tracks", "numeric_values",
                        "email_values", "date_values", "label_values",
                    }:
                        if field in row:
                            row[field] = []
            if (collected["next_offset"] is None and offset == 0
                    and collected["observed"] > len(rows)):
                # Membership was revalidated while replaying the persisted
                # boundary; represent now-missing members explicitly and
                # preserve incomplete coverage.
                for member in collected["members"][len(rows):]:
                    rows.append({field: member.get(field) for field in fields})
                content_complete = False
        return filter_reduce_project(
            self,
            collected=collected,
            rows=rows,
            content_complete=content_complete,
            fields=fields,
            labels=labels,
            native_unit_truncated=native_unit_truncated,
            predicate_labels=predicate_labels,
            reduce=reduce,
            reduce_label=reduce_label,
            reduction_fields=reduction_fields,
            set_id=set_id,
            unit_lineage=unit_lineage,
            where=where,
        )
