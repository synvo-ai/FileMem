"""Turning a model's tool call into a checked and routed request."""

import json
import stat
from dataclasses import replace
from pathlib import Path

from filemem.agent.messages import facade_enabled, legacy_surface
from filemem.agent.perception.policy import ESCALATING_TOOLS
from filemem.agent.service import RunService
from filemem.agent.tools.read_arguments import (
    check_direct_read,
    check_document_selection,
    check_pdf_selectors,
    check_result_reference,
)
from filemem.agent.tools.request import (
    FOCUSED_TEXT,
    IMAGE,
    PDF_PAGES,
    PDF_TABLE,
    TEXT,
    ReadRequest,
    ToolRequest,
)
from filemem.errors import FileMemError
from filemem.harness.facade import translate as translate_facade_call
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES

MAX_READ_CHUNKS = 10

# These tools check their own arguments. The promotion names are accepted even
# when a retained workspace still advertises the older tool surface, so that a
# valid promotion request is never reported as an unknown tool.
PROMOTION_TOOLS = frozenset({
    "caption_video_sparse", "caption_video_dense", "caption_video_query",
    "transcribe_audio", "parse_document",
})
COMPACT_SURFACE_TOOLS = frozenset({
    "screen_video_candidates", "analyze_set", "search", "load_skill",
})


def _json_object(call):
    """Return the call's arguments when they are a JSON object, else None."""
    try:
        args = json.loads(call.arguments)
    except (TypeError, json.JSONDecodeError):
        return None
    return args if isinstance(args, dict) else None


def canonical_arguments(call):
    """Return the arguments in a form that is equal for equal requests."""
    try:
        return json.dumps(
            json.loads(call.arguments),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, json.JSONDecodeError):
        return call.arguments


class RequestNormalizer(RunService):
    """Turning a model's tool call into a checked and routed request."""

    def normalize(self, call):
        """Repair, check and route one call; raise ``FileMemError`` if it is invalid."""
        facade = facade_enabled(self.run.settings)
        self._require_set_followup(call, facade)
        request = ToolRequest(call=call, facade=facade)
        read_notice = self._open_read(request) if facade and call.name == "read" else None
        self._point_to_named_source(request)
        if request.read is not None:
            self._bound_read_limit(request)
            self._route_read(request.read)
        self._require_escalation_allowed(request)
        if not self._checks_its_own_arguments(request):
            if request.read is not None and request.read.route != TEXT:
                request.args = request.read.args
                check_direct_read(request.args, request.read.route == IMAGE)
            else:
                self._translate_and_validate(request)
        request.argument_notice = request.argument_notice or read_notice
        return request

    @staticmethod
    def _checks_its_own_arguments(request):
        name = request.call.name
        return name in PROMOTION_TOOLS or (request.facade and name in COMPACT_SURFACE_TOOLS)

    def _require_set_followup(self, call, facade):
        """Hold other tools back while a planned set still has unread pages."""
        if not self.run.coverage_followup_required or call.name == "analyze_set":
            return
        pages = self.run.set_pages
        args = _json_object(call) or {}
        if facade and call.name == "read":
            if "result_ref" in args:
                allowed = pages.pending_result_ref(args.get("result_ref"))
            else:
                source_id, paths = args.get("source_id"), args.get("paths")
                allowed = pages.pending_member(source_id, args.get("path")) or (
                    isinstance(paths, list) and len(paths) >= 2
                    and all(pages.pending_member(source_id, path) for path in paths)
                )
        else:
            allowed = call.name == "read_result" and pages.pending_result_ref(args.get("ref"))
        if not allowed:
            raise FileMemError(
                "A planned evidence set has another page. Continue that exact set, "
                "read a member from its current page, or reopen that page's compacted "
                "result ref; do not search, read unrelated files, or answer yet.",
                "set_coverage_required",
                1,
            )

    def _open_read(self, request):
        """Parse and check a ``read``; reopening a stored result needs no routing."""
        request.call, notice = self._repair_read(request.call)
        try:
            args = json.loads(request.call.arguments)
        except (TypeError, json.JSONDecodeError) as exc:
            raise FileMemError("read arguments must be a JSON object.", "invalid_tool", 2) from exc
        if isinstance(args, dict) and "result_ref" in args:
            check_result_reference(args)
            request.call = translate_facade_call(request.call)
            return notice
        check_document_selection(args)
        check_pdf_selectors(args)
        request.read = ReadRequest(args)
        return notice

    def _point_to_named_source(self, request):
        """Mention a file named in the question that has not been read yet.

        A filename match is navigation guidance, not evidence or a publication
        rule, and the named file can be unrelated to the question. The call is
        refused only when publication gates are explicitly enforced.
        """
        named = self.run.question_anchor_candidate
        if named is None or self.run.question_anchor_content_read:
            return
        if request.read is not None:
            args = request.read.args
            if args.get("source_id") == named["source_id"] and (
                    args.get("path") == named["path"] or named["path"] in args.get("paths", [])):
                return
        message = (
            "The search found a source whose filename matches a name in the user's question. "
            "Read that exact source_id/path before searching other files or answering: "
            + json.dumps(named, ensure_ascii=False)
        )
        if (not self.run._advisory_gates_active()
                and self.run.settings.get("harness.publication_gates", "advisory") == "enforce"):
            raise FileMemError(message, "question_anchor_read_required", 1)
        request.controller_notices.append(message)

    def _bound_read_limit(self, request):
        """Lower oversized reads instead of spending a correction turn on them.

        On planned tasks an opening read returns one chunk, so that a broad
        question does not fill the context with the first file it finds.
        """
        read, args = request.read, request.read.args
        if "question" in args and not args["question"].strip():
            args.pop("question")
        limit = args.get("limit")
        if limit is not None and limit > MAX_READ_CHUNKS:
            read.limit_before_bounding = limit
            args["limit"] = MAX_READ_CHUNKS
        is_opening_read = (
            "start_line" not in args and not args.get("question")
            and read.suffix not in IMAGE_SUFFIXES
        )
        if not is_opening_read or not self.run.plan.is_required():
            return
        if not read.batch:
            if args.get("limit", 5) == 1:
                return
            if read.limit_before_bounding is None:
                read.limit_before_bounding = args.get("limit", 5)
        args["limit"] = 1
        request.call = replace(request.call, arguments=json.dumps(args, ensure_ascii=False))

    def _route_read(self, read):
        """Choose between extracted text and a rendered page or image."""
        args = read.args
        if read.suffix == ".pdf":
            read.route = self._route_pdf(read)
        if "question" in args and "start_line" in args and not read.looks_at_pixels:
            # A question asks for ranked excerpts and start_line for a sequential
            # page. Keep the question rather than return an unrelated chunk.
            args.pop("start_line")
            read.start_line_ignored = True
        if read.suffix in IMAGE_SUFFIXES:
            read.route = IMAGE
        elif read.route == TEXT and not read.batch and args.get("question"):
            read.route = FOCUSED_TEXT

    def _route_pdf(self, read):
        from filemem.files.visual_detail import enabled as table_detail_enabled

        args, representation = read.args, read.args.get("representation")
        wants_pixels = bool(
            args.get("question")
            and representation not in {"text", "visual"}
            and self.run.pdf_pages.question_needs_visual_inspection(self.run.question)
        )
        read.needs_page_locus = wants_pixels and "start_line" not in args
        if representation == "text":
            return TEXT
        if "start_line" in args and table_detail_enabled(
                self.run.settings, args.get("question"), modality="pdf"):
            return PDF_TABLE
        # A question alone must not turn ordinary text retrieval into a
        # rendered-page model call. A visual question without a locator first
        # needs ranked text and actual page choices, not the opening pages.
        if args.get("question") and (
                representation == "visual" or (wants_pixels and not read.needs_page_locus)):
            return PDF_PAGES
        return TEXT

    def _require_escalation_allowed(self, request):
        if self.run.settings.get("harness.escalation_policy", "certified") != "never":
            return
        if (request.call.name in ESCALATING_TOOLS or request.call.name == "watch_video"
                or (request.read is not None and request.read.looks_at_pixels)):
            raise FileMemError(
                "Escalation is disabled by harness.escalation_policy=never.",
                "escalation_disabled", 1,
            )

    def _translate_and_validate(self, request):
        """Check a call against the schema of the executor tool that serves it."""
        from filemem.harness.tools import repair_plan_call

        call = request.call
        if request.facade:
            try:
                call = translate_facade_call(call)
            except (TypeError, ValueError) as exc:
                # Arguments come from the model and may be malformed. Report that
                # as a tool error; it must not escape and stop the daemon.
                raise FileMemError(
                    "Tool arguments were not valid JSON; do not retry the same "
                    f"malformed call. Provide a JSON object for {call.name}.",
                    "invalid_tool", 2,
                ) from exc
        _, clamp_limit, validate_call = legacy_surface()
        call, notice = clamp_limit(call)
        call, plan_notice = repair_plan_call(call)
        notice = notice or plan_notice
        if request.facade and call.name == "grep":
            call, grep_notice = self._repair_grep(call)
            notice = notice or grep_notice
        args = validate_call(call)
        if request.facade and call.name == "grep":
            self._require_one_file(args)
        request.call, request.args, request.argument_notice = call, args, notice

    def _require_one_file(self, args):
        if not args.get("source_id"):
            raise FileMemError(
                "Facade grep requires the source_id returned by search.",
                "invalid_tool", 2,
            )
        _, _, info = self.run.filesystem.resolve(args)
        if not stat.S_ISREG(info.st_mode):
            raise FileMemError(
                "Facade grep accepts one exact file path, not a directory. "
                "Use search to select relevant files, then pass each exact "
                "source-relative file path.",
                "invalid_tool", 2,
            )

    def _repair_read(self, call):
        """Repair unambiguous facade read slips instead of burning a model turn.

        Result mode ignores a stray path/source_id next to result_ref. A
        one-document list uses the single-document path. A batch limit is
        lowered to its maximum and a missing source_id is filled only when
        exactly one authorized source is active.
        """
        try:
            args = json.loads(call.arguments)
        except (TypeError, ValueError, RecursionError):
            return call, None
        if not isinstance(args, dict):
            return call, None
        notes = []
        if isinstance(args.get("result_ref"), str):
            for key in ("path", "paths", "source_id", "question", "start_line", "limit"):
                if key in args:
                    args.pop(key)
                    notes.append(f"{key} ignored in result mode")
            limit = args.get("result_limit")
            if type(limit) is int and limit > 12000:
                args["result_limit"] = 12000
                notes.append("result_limit lowered to 12000")
        else:
            paths = args.get("paths")
            if (
                "path" not in args
                and isinstance(paths, list)
                and len(paths) == 1
                and isinstance(paths[0], str)
                and 0 < len(paths[0]) <= 1000
                and Path(paths[0]).suffix.casefold() not in (IMAGE_SUFFIXES | AUDIO_SUFFIXES | VIDEO_SUFFIXES)
            ):
                args["path"] = args.pop("paths")[0]
                notes.append("one document in paths used as path")
            if "paths" in args and type(args.get("limit")) is int and args["limit"] > 2:
                notes.append(f"batch limit {args['limit']} lowered to 2")
                args["limit"] = 2
            if not args.get("source_id") and ("path" in args or "paths" in args):
                active = [row["id"] for row in self.run.app.sources() if row.get("active")]
                if len(active) == 1:
                    args["source_id"] = active[0]
                    notes.append("source_id defaulted to the only active source")
        if not notes:
            return call, None
        return replace(call, arguments=json.dumps(args, ensure_ascii=False)), "read: " + "; ".join(notes) + "."

    def _repair_grep(self, call):
        """Repair unambiguous facade grep slips instead of burning a model turn.

        Context bounds are lowered to the schema maximum and a missing
        source_id is filled only when exactly one authorized source is active.
        Anything else still reaches the normal validator.
        """
        try:
            args = json.loads(call.arguments)
        except (TypeError, ValueError, RecursionError):
            return call, None
        if not isinstance(args, dict):
            return call, None
        notes = []
        for key, maximum in (("before", 5), ("after", 5), ("offset", 10000)):
            value = args.get(key)
            if type(value) is int and value > maximum:
                args[key] = maximum
                notes.append(f"{key} {value} exceeds {maximum}; used {maximum}")
        if not args.get("source_id"):
            active = [row["id"] for row in self.run.app.sources() if row.get("active")]
            if len(active) == 1:
                args["source_id"] = active[0]
                notes.append("source_id defaulted to the only active source")
        if not notes:
            return call, None
        return replace(call, arguments=json.dumps(args, ensure_ascii=False)), "grep: " + "; ".join(notes) + "."
