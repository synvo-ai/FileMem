"""The analyze_set tool: collecting, filtering and reducing a set of files."""

import copy
import json
import re
from pathlib import Path

from filemem.agent.answers.wording.coverage import classify_coverage
from filemem.agent.service import RunService
from filemem.agent.sets.request import (
    MAX_PAGE,
    SCOPE_FIELDS,
    SetRequest,
    check_projection,
    groups_by_directory,
    parse_arguments,
    scope_of,
)
from filemem.errors import FileMemError

# Date projections attach citations to every member, so a first page is small
# enough not to exhaust the selected-evidence budget in one call.
_FIRST_DATED_PAGE = 20
_DOCUMENT_EXTENSIONS = {"pptx", "xlsx", "pdf", "docx"}
_MONTH_AND_YEAR = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
    r"[^\n]{0,48}\b(?:19|20)\d{2}\b",
    re.IGNORECASE,
)
_DATE_WORDS = re.compile(r"\b(date|dates|year|month|day|after|before|since|until)\b", re.IGNORECASE)


class SetAnalysis(RunService):
    """The analyze_set tool: collecting, filtering and reducing a set of files."""

    def analyze(self, call):
        # A rejected replacement must not erase the old pending obligation.
        # Keep newly observed evidence/lineage conservatively; roll back only
        # collection-control receipts changed by an explicit replacement.
        receipts_before = copy.deepcopy(self.run.coverage_receipts)
        pending_before = self.run.coverage_followup_required
        self.run.profile_scope_notice = None
        self.run.tracing.event("analyze", "started", "analyze_set")
        try:
            result = self._analyze(call)
            if self.run.profile_scope_notice and isinstance(result, dict):
                result["profile_scope_notice"] = self.run.profile_scope_notice
            receipt = self.run.coverage_receipts[-1] if self.run.coverage_receipts else {}
            self.run.tracing.event("analyze", "completed", "analyze_set",
                           coverage="complete" if receipt.get("complete") is True else
                               "partial" if receipt.get("complete") is False else "unknown",
                           members=len(receipt.get("member_refs", [])))
            return result
        except Exception:
            self.run.tracing.event("analyze", "failed", "analyze_set")
            if any(
                after.get("superseded_reason") == "explicit_scope_refinement"
                and not before.get("superseded")
                for before, after in zip(receipts_before, self.run.coverage_receipts)
            ):
                self.run.coverage_receipts = receipts_before
                self.run.coverage_followup_required = pending_before
            raise

    def _analyze(self, call):
        """Resolve the scope, collect one page of members, then project its fields."""
        args = parse_arguments(call)
        self.run.set_scope.default_source(args)
        if groups_by_directory(args):
            return self._directory_overview(args)
        request = SetRequest(
            args, group_operation=args.get("reduce") if args.get("group_by") is not None else None)
        self.run.set_scope.resolve(request)
        if request.args.get("text_match") not in (None, "any", "all"):
            raise FileMemError("analyze_set text_match must be 'any' or 'all'.", "invalid_tool", 2)
        self.run.topic_advice.check_text_filter(request.args)
        self._add_date_fields(request)
        check_projection(request)
        self.run.topic_advice.check_extension_only(request.args)
        self._choose_page(request)
        collected = self._collect(request)
        self._require_countable(request, collected)
        if request.is_continuation:
            collected["continuation_applied"] = True
        if request.replaced_set_id is not None:
            collected["boundary_notice"] = (
                "The prior incomplete candidate set was superseded by this explicit "
                "new filter. Assess coverage and claims against this new set only."
            )
        collected["coverage_status"] = classify_coverage(collected)
        self._require_workbook_read(request)
        self.run.coverage_receipts.append(self._receipt(request, collected))
        self.run.coverage_followup_required = bool(
            (self.run.plan.is_required() or request.groups)
            and collected.get("next_offset") is not None
        )
        if request.fields is None:
            result = self._members_only(request, collected)
        else:
            result = self.run.set_projection.project(request, collected)
        self.run.media_recovery.attach_partial(result, request.args)
        return result

    def _directory_overview(self, args):
        """Cheap navigation-only per-directory counts; live checks happen inside collect."""
        if set(args) - {"source_id", "extension", "status", "level", "text", "text_match",
                        "path_prefix", "group_by", "directory_depth", "limit", "fields"}:
            raise FileMemError(
                "group_by directory accepts only source_id, extension, status, level, text, text_match, "
                "path_prefix, directory_depth and limit; it is a navigation overview, not a projection set.",
                "invalid_tool", 2)
        if set(args["group_by"]) - {"field"}:
            raise FileMemError("group_by directory takes no label.", "invalid_tool", 2)
        depth = args.get("directory_depth", 2)
        if type(depth) is not int or not 1 <= depth <= 4:
            raise FileMemError("directory_depth must be an integer 1-4.", "invalid_tool", 2)
        groups = args.get("limit", 40)
        if type(groups) is not int or groups < 1:
            raise FileMemError("analyze_set limit must be a positive integer.", "invalid_tool", 2)
        collected = self.run.app.collect(
            source_id=args.get("source_id"), extension=args.get("extension"), status=args.get("status"),
            level=args.get("level"), text=args.get("text"), text_match=args.get("text_match"),
            path_prefix=args.get("path_prefix"), limit=1, persist=False,
            directory_depth=depth, directory_groups=min(groups, 100),
        )
        result = {
            "directory_overview": collected["directory_overview"],
            "scope_filters": {key: args[key] for key in SCOPE_FIELDS if args.get(key) is not None},
            "observed": collected["observed"], "exhaustive": collected["exhaustive"],
            "unavailable": collected["unavailable"], "text_coverage": collected.get("text_coverage"),
            "citable": False,
            "next_action": (
                "Navigation metadata only (not citable). Pick the relevant directory and call analyze_set "
                "again with path_prefix set to that exact directory (plus extension if needed), or "
                "search/read the files; do not page the whole inventory."),
        }
        if collected.get("extension_variant_hint"):
            result["extension_variant_hint"] = collected["extension_variant_hint"]
        return result

    def _add_date_fields(self, request):
        """When the question selects by date, project every member's path and dates.

        Columns that the date projection already covers are dropped to keep the
        page small. Other requested columns stay, and unsupported names still
        fail validation.
        """
        question = self.run.question
        request.selects_by_date = bool(
            self.run.plan.is_required()
            and (_MONTH_AND_YEAR.search(question) or _DATE_WORDS.search(question))
        )
        if not request.selects_by_date:
            return
        covered = {"start", "end", "summary", "status", "source_id"}
        fields = request.fields if isinstance(request.fields, list) else []
        requested = [field for field in fields if field not in covered]
        if not {"date_values", "label_values"} & set(requested):
            requested.append("label_values" if request.args.get("where") else "date_values")
        request.args["fields"] = list(dict.fromkeys(["path", *requested]))

    def _choose_page(self, request):
        """Set the page size and refuse to leave another set half read.

        Oversized limits are lowered rather than rejected. On planned tasks the
        first page covers the whole set when it fits, because small models
        otherwise draw conclusions from a first page of 50 rows.
        """
        args = request.args
        limit, offset = args.get("limit", 50), args.get("offset", 0)
        if type(limit) is not int or limit < 1:
            raise FileMemError("analyze_set limit must be a positive integer.", "invalid_tool", 2)
        if type(offset) is not int or not 0 <= offset <= 10000:
            raise FileMemError("analyze_set offset must be 0–10000.", "invalid_tool", 2)
        request.page_limit = min(limit, MAX_PAGE)
        if self.run.plan.is_required():
            self._require_pending_page(args.get("set_id"), offset)
            if request.starts_new_set and offset == 0:
                certifies_count = args.get("where") and args.get("reduce") == "count"
                if request.selects_by_date and not certifies_count:
                    request.page_limit = min(limit, _FIRST_DATED_PAGE)
                else:
                    request.page_limit = MAX_PAGE
        if request.page_limit != limit:
            args["limit"] = request.page_limit

    def _require_pending_page(self, set_id, offset):
        pending = self.run.set_scope.pending_page()
        if pending is not None and (set_id, offset) != (pending["set_id"], pending["next_offset"]):
            raise FileMemError(
                "Continue the already paged evidence set before starting or "
                "paging another set. Use exactly "
                f"set_id={pending['set_id']}, offset={pending['next_offset']}, "
                f"limit={pending.get('limit')}, fields={pending.get('fields')}, "
                f"labels={pending.get('labels')}.",
                "invalid_tool",
                2,
            )

    def _collect(self, request):
        args = request.args
        if not request.starts_new_set:
            return self._collect_page(request)
        cache_key = json.dumps(
            {key: args.get(key) for key in (*SCOPE_FIELDS, "reduce", "offset", "limit")},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if cache_key not in self.run._set_cache:
            self.run._set_cache[cache_key] = self.run.app.collect(
                source_id=args.get("source_id"), extension=args.get("extension"),
                status=args.get("status"), level=args.get("level"), text=args.get("text"),
                text_match=args.get("text_match"),
                path_prefix=args.get("path_prefix"),
                path_exact=args.get("path"),
                # A field projection owns its reduction. Passing reduce to
                # collect as well would silently reduce size_bytes before
                # map_extract validates the requested numeric projection.
                reduce=args.get("reduce") if request.fields is None else None,
                offset=args.get("offset", 0),
                limit=request.page_limit, persist=True,
            )
        return copy.deepcopy(self.run._set_cache[cache_key])

    def _collect_page(self, request):
        args = request.args
        conflicting = [
            key for key in (*SCOPE_FIELDS, "reduce", "reduce_label")
            if key != "source_id" and args.get(key) is not None
        ]
        if request.is_continuation and request.groups and "reduce_label" in conflicting:
            conflicting.remove("reduce_label")
        if conflicting or args.get("persist"):
            raise FileMemError(
                "set_id continues an existing set and cannot be combined with filters, "
                "reductions or persist. To start a new set with these filters, omit set_id "
                "(keep source_id); to continue paging, send only set_id and offset.",
                "invalid_tool", 2,
            )
        return self.run.app.collect(
            source_id=args.get("source_id"), set_id=args["set_id"],
            offset=args.get("offset", 0), limit=request.page_limit,
        )

    def _require_countable(self, request, collected):
        """An exact filtered count needs every candidate on one page."""
        if (request.args.get("where") and request.args.get("reduce") == "count"
                and collected.get("next_offset") is not None):
            self.run.coverage_followup_required = False
            raise FileMemError(
                "A filtered exact count is not certified because the candidate set exceeds "
                "the 200-member single-projection bound. Narrow the source-relative set or "
                "use a non-count paged projection with explicit partial coverage.",
                "aggregate_set_too_large",
                1,
            )

    def _require_workbook_read(self, request):
        """Ask for a citable read before projecting the rows of one exact workbook."""
        path, source_id = request.args.get("path"), request.args.get("source_id")
        if (not isinstance(path, str) or Path(path).suffix.casefold() != ".xlsx"
                or "spreadsheet_rows" not in (request.fields or ())):
            return
        was_read = any(
            item.id in self.run._read_delivered_evidence_ids
            and item.source_id == source_id
            and self.run._relative(item) == path
            for item in self.run.evidence.values()
        )
        if not was_read:
            raise FileMemError(
                "This exact workbook is selected, but its row projection is large "
                "and is navigation data rather than citable source evidence. Read "
                "the selected XLSX with the facade read tool and a focused question; "
                "it returns bounded, located R1 cell text with citation labels. Use "
                "spreadsheet_rows only if row navigation is still needed after that read.",
                "content_lookup_required",
                1,
                details={
                    "reason": "exact_workbook_projection_requires_source_read",
                    "source_id": source_id,
                    "path": path,
                },
            )

    def _receipt(self, request, collected):
        """What later checks need to know about the coverage of this page."""
        args, spec = request.args, collected.get("spec") or {}
        # Later pages of an advised set inherit its advice.
        advised = self.run.profile_scope_notice is not None or (
            not request.starts_new_set and any(
                receipt.get("profile_scope_advised") and receipt.get("set_id") == args["set_id"]
                for receipt in self.run.coverage_receipts
            )
        )
        scope = scope_of(args) if request.recorded_scope is None else request.recorded_scope
        return {
            "profile_scope_advised": advised,
            "source_id": args.get("source_id"),
            "set_id": collected.get("set_id"), "exhaustive": bool(collected.get("exhaustive")),
            "offset": int(collected.get("offset", 0)),
            "next_offset": collected.get("next_offset"),
            "limit": request.page_limit,
            "coverage_status": collected["coverage_status"],
            "observed": collected.get("observed"), "count": collected.get("count"),
            "reduction": collected.get("reduction"), "coverage": collected.get("coverage", ""),
            "text_coverage": copy.deepcopy(collected.get("text_coverage")),
            "extension": str(args.get("extension") or "").casefold().lstrip("."),
            "profile_filter_text": spec.get("text"),
            "fields": list(request.fields or []),
            "labels": list(request.labels or []),
            "where": copy.deepcopy(args.get("where") or []),
            "scope_filters": copy.deepcopy(scope),
            "profile_candidate_filter": not advised and any(
                spec.get(key) for key in ("text", "path_prefix", "path_exact", "extension")),
            "member_refs": sorted({
                (member.get("source_id"), member.get("path"))
                for member in collected.get("members", [])
                if isinstance(member, dict)
                and isinstance(member.get("source_id"), str)
                and isinstance(member.get("path"), str)
                and member.get("kind", "file") == "file"
            }),
        }

    def _members_only(self, request, collected):
        """Finish a call that lists members without projecting any field."""
        from filemem.files.set_boundary import projection_coverage_receipt

        text_status = (collected.get("text_coverage") or {}).get("status", "complete")
        coverage = collected["coverage_receipt"] = projection_coverage_receipt(self.run.app, collected, {
            "rows": collected.get("members", []),
            "complete": bool(collected.get("exhaustive") and collected.get("next_offset") is None
                             and text_status == "complete"),
            "content_complete": None,
        })
        receipt = self.run.coverage_receipts[-1]
        receipt["boundary_entries"] = coverage.pop("_boundary_entries", [])
        receipt["coverage_receipt"] = copy.deepcopy(coverage)
        next_action = self._next_action(request, collected)
        if next_action:
            collected["next_action"] = next_action
        else:
            self.run.set_pages.complete_chain(collected.get("set_id"), None, request.labels)
        return collected

    @staticmethod
    def _next_action(request, collected):
        """What is still missing from this member list, or None when nothing is."""
        if collected.get("next_offset") is not None:
            return (
                "Coverage is paged, not complete. Call analyze_set again with "
                f"set_id={collected['set_id']} and offset={collected['next_offset']} "
                "before making an exhaustive claim."
            )
        if not collected.get("exhaustive", False):
            return "Coverage is incomplete; do not treat count or absence as exhaustive."
        text_coverage = collected.get("text_coverage")
        if isinstance(text_coverage, dict) and text_coverage.get("status") != "complete":
            return (
                "The catalog boundary was scanned, but the text predicate only searched "
                "currently indexed chunks. Some files in scope have no indexed body text; "
                "do not infer that matching content is absent. Promote relevant candidates "
                "or report this text-coverage gap."
            )
        if str(request.args.get("extension") or "").casefold().lstrip(".") in _DOCUMENT_EXTENSIONS:
            return (
                "Set membership is complete, but native layout/content fields are not projected. "
                "Call analyze_set again with fields=presentation_fields, spreadsheet_rows, spreadsheet_values, "
                "or native_fields as appropriate before making a visual/document claim."
            )
        return None
