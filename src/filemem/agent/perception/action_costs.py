"""Measured cost of perception actions, used to rank escalation options."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

from filemem.agent.service import RunService
from filemem.agent.evidence.source_files import agent_source_digest
from filemem.harness.contracts import ToolCall
from filemem.ingestion import IMAGE_SUFFIXES


class ActionCosts(RunService):
    """Measured cost of perception actions, used to rank escalation options."""

    def _vision_action_latency_samples(self, source_id, path, accepted_tools):
        """Successful same-source/path/provider/tool latency samples."""
        main_tools = {
            "portable_vision", "pdf_visual", "pdf_query_visual", "office_visual",
        }
        routes = []
        for tool in accepted_tools:
            if tool == "portable_document":
                document_settings = {**self.run.settings, "models.vision.backend": "mineru"}
                endpoint, model = self.run.app._vision_destination(document_settings)
                routes.append((
                    tool, "mineru", model, endpoint,
                ))
            elif tool in main_tools:
                routes.append((
                    tool, "main", self.run.settings.get("models.answering.model"),
                    self.run.settings.get("models.answering.base_url"),
                ))
            elif tool == "inspect_image":
                backend = self.run.settings.get("models.vision.backend")
                if backend == "main":
                    model = self.run.settings.get("models.answering.model")
                    destination = self.run.settings.get("models.answering.base_url")
                else:
                    model = self.run.settings.get("models.vision.model")
                    destination = self.run.settings.get("models.vision.base_url")
                routes.append((tool, backend, model, destination))
        routes = list(dict.fromkeys(routes))
        rows = []
        # Several accepted tools can share one route. Read its usage rows once
        # so the sample count and median do not depend on tool alias count.
        for backend, model, destination in dict.fromkeys(route[1:] for route in routes):
            if not (backend and model and destination):
                continue
            rows.extend(self.run.app.store.db.execute(
                "SELECT duration_ms,detail,backend,model,destination FROM usage_records "
                "WHERE source_id=? AND path=? AND operation='vision' "
                "AND backend=? AND model=? AND destination=? "
                "ORDER BY started_at DESC LIMIT 40",
                (source_id, str(path), backend, model, destination),
            ).fetchall())
        values = []
        for row in rows:
            try:
                detail = json.loads(row["detail"] or "{}")
            except (TypeError, ValueError):
                continue
            if (not isinstance(detail, dict)
                    or detail.get("success") is False
                    or not any(
                        detail.get("tool") == tool
                        and backend == row["backend"]
                        and model == row["model"]
                        and destination == row["destination"]
                        for tool, backend, model, destination in routes
                    )
                    or type(row["duration_ms"]) is not int
                    or row["duration_ms"] < 0):
                continue
            values.append(row["duration_ms"])
        return values

    def vision_latency_ms(self, source_id, path, accepted_tools):
        """Median successful latency for matching provider/tool observations."""
        values = sorted(self._vision_action_latency_samples(source_id, path, accepted_tools))
        if not values:
            return None
        middle = len(values) // 2
        return (values[middle] if len(values) % 2
                else (values[middle - 1] + values[middle]) / 2)

    def measure_vision(self, source_id, path, accepted_tools, expected_calls=1):
        """Measured-route latency estimate; not exact-producer cost calibration.

        Historical rows bind source/path/backend/model/destination/tool, not the
        processing fingerprint. The receipt preserves this narrower scope. No
        samples or an unusable zero median stays unknown.
        """
        from filemem.knowledge.analysis.escalation import MeasuredCost

        values = sorted(self._vision_action_latency_samples(source_id, path, accepted_tools))
        if not values:
            return None
        middle = len(values) // 2
        median = (values[middle] if len(values) % 2
                  else (values[middle - 1] + values[middle]) / 2)
        if median <= 0:
            return None
        return MeasuredCost(
            median * max(1, int(expected_calls)), "provider_wall_ms",
            "usage_records:same_source_path_backend_model_destination_tool:"
            + ",".join(sorted(accepted_tools)) + f":expected_calls={expected_calls}",
            len(values),
        )

    def cost_key(self, call):
        """Opaque exact-argument cost class within this run; unknown on failure.

        No query/content is stored by this identity. All managed settings and
        known target versions are bound conservatively; a new query, source
        version, producer or run cannot inherit a prior timing. This is not a
        cross-file size/shape model or an estimate for an unobserved action.
        """
        import inspect
        import marshal

        try:
            if (not isinstance(call, ToolCall) or not isinstance(call.name, str)
                    or not call.name or not isinstance(call.arguments, str)
                    or len(call.arguments) > 200000):
                return None
            def unique(pairs):
                result = dict(pairs)
                if len(result) != len(pairs):
                    raise ValueError("duplicate arguments")
                return result
            def invalid_constant(value):
                raise ValueError("non-finite argument")
            args = json.loads(call.arguments, object_pairs_hook=unique,
                              parse_constant=invalid_constant)
            if not isinstance(args, dict):
                return None
            paths = args.get("paths", [args["path"]] if "path" in args else [])
            if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
                return None
            versions = sorted({
                (item.source_id, item.path, item.version)
                for item in self.run.evidence.values()
                if item.source_id == args.get("source_id") and (
                    not paths or any(item.path == path or item.path.endswith("/" + path)
                                     for path in paths))
            })
            modes = {
                "parse_document": (("builtin.mineru.portable", "document"),),
                "transcribe_audio": (("builtin.asr.portable", "audio"),),
                "caption_video_sparse": (("builtin.vision.portable_video", "sparse"),),
                "caption_video_dense": (("builtin.vision.portable_video.dense", "dense"),),
                "caption_video_query": (("builtin.vision.portable_video.query", "query"),),
            }.get(call.name, ())
            if call.name == "inspect_image":
                representation = ("attachment_query" if args.get("attachment") else
                                  "image_region_query" if args.get("region") or args.get("regions") else
                                  "pdf_page_query" if args.get("page") is not None else "image_query")
                modes = (("builtin.vision.inspect", representation if args.get("question") else None),)
            elif call.name == "read":
                suffixes = {Path(path).suffix.casefold() for path in paths}
                if suffixes & IMAGE_SUFFIXES:
                    modes = (("builtin.vision.inspect", "image_query"),) if args.get("question") else (
                        ("builtin.vision", "whole_image_caption"),)
                elif ".pdf" in suffixes and args.get("question"):
                    modes = (("builtin.pdf.visual.query", "visual_query"),)
            if call.name == "parse_document" and any(
                    Path(path).suffix.casefold() in {".docx", ".pptx", ".xlsx"} for path in paths):
                modes = (("builtin.office_r2.mineru", "document"),
                         ("builtin.office.visual", "document"))
            producers = [self.run.observation_identity.producer_identity(
                extractor, representation,
                self.run.observation_identity.run_fingerprint(extractor, representation),
            ) for extractor, representation in modes]
            code = hashlib.sha256(agent_source_digest().encode())
            # Version 0 avoids mutable string-intern/reference encodings
            # making identical loaded code hash differently after a call.
            code.update(marshal.dumps(inspect.unwrap(self.run.app._retrieve).__code__, 0))
            set_page = None
            if call.name == "analyze_set" and args.get("set_id") is not None:
                pending = self.run.set_pages.pending_receipt()
                if (pending is None or pending.get("set_id") != args["set_id"]
                        or type(pending.get("offset")) is not int
                        or type(pending.get("next_offset")) is not int):
                    return None
                set_page = {field: pending.get(field) for field in (
                    "source_id", "set_id", "offset", "next_offset", "limit", "fields",
                    "labels", "where", "scope_filters", "version", "generation",
                )}
            payload = {"policy": "same-run-exact-action-wall-v1", "run": self.run.id,
                       "operation": call.name, "arguments": args, "settings": self.run.settings,
                       "revision": self.run.revision, "versions": versions, "set_page": set_page,
                       "trace_content": self.run.trace_content,
                       "producers": producers, "code": code.hexdigest()}
            return hashlib.sha256(json.dumps(
                payload, sort_keys=True, ensure_ascii=False, allow_nan=False,
                separators=(",", ":"),
            ).encode()).hexdigest()
        except Exception:
            # Cost instrumentation is optional, never a new tool failure path.
            return None

    def query_shape_cost_key(self, call):
        """Same target/producer/request shape, with no query text persisted.

        Source/version and all non-query arguments stay exact. Unknown target
        versions cannot produce a transferable shape measurement. This does
        not transfer between pages, regions, sources or runs.
        """
        from filemem.knowledge.analysis.action_costs import query_shape_arguments

        try:
            if not isinstance(call, ToolCall):
                return None
            args = json.loads(call.arguments)
            shaped = query_shape_arguments(call.name, args)
            if shaped is None or not isinstance(args.get("source_id"), str):
                return None
            # The exact parser rejects duplicate/non-finite arguments before
            # an eligible request may contribute any profile measurement.
            if self.cost_key(call) is None:
                return None
            path = args.get("path")
            if not isinstance(path, str) or not path:
                return None
            targets = [item for item in self.run.evidence.values()
                       if item.source_id == args["source_id"]
                       and (item.path == path or item.path.endswith("/" + path))]
            if not targets or any(not isinstance(item.version, str) or not item.version for item in targets):
                return None
            # Exact source version fixes input bytes/geometry/duration; page,
            # region, interval and frame count remain exact arguments as well.
            encoded = json.dumps(shaped, sort_keys=True, allow_nan=False)
            return self.cost_key(replace(call, arguments=encoded))
        except Exception:
            return None

    def measure(self, call):
        """Actual total timing: exact request first, then declared query shape."""
        from filemem.knowledge.analysis.escalation import MeasuredCost
        from filemem.knowledge.analysis.action_costs import measured_query_shape_cost, total_action_sample

        try:
            key = self.cost_key(call)
        except Exception:
            return None
        if key is None:
            return None
        values = []
        for row in self.run.trace:
            if (not isinstance(row, dict) or row.get("cost_key") != key
                    or row.get("tool") != call.name or row.get("outcome") != "ok"
                    or row.get("success") is not True or not total_action_sample(row)):
                continue
            value = row.get("wall_ms")
            try:
                if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                    values.append(value)
            except OverflowError:
                continue
        values.sort()
        if not values:
            return measured_query_shape_cost(
                self.run.trace, key=self.query_shape_cost_key(call), operation=call.name,
            )
        middle = len(values) // 2
        median = (values[middle] if len(values) % 2
                  else values[middle - 1] / 2 + values[middle] / 2)
        if median == 0:
            return 0.0  # measured zero: distinct from unknown (None); never ranked
        return MeasuredCost(
            median, "action_wall_ms", "same_run_exact_arguments_settings_producer_versions:" + key,
            len(values),
        )
