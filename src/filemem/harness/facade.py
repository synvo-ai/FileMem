"""The bounded production model-facing tool contract.

Execution remains application-owned. This module defines the bounded
model-facing schema and compatibility translation; each operation is explicitly
allowlisted, and filesystem calls retain their live application checks.
"""

import json
from filemem.harness.contracts import SET_PROJECTION_FIELDS, ToolCall, definition
from filemem.harness.plan_schema import UPDATE_PLAN_TOOL

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


PRO_GUIDE = " Use it for claims about recurring personal patterns or habits: owner_only=true for the owner's own habits, an explicit start/end window, and group_by=weekday (groups are weekday numbers 1-7, 1=Monday, UTC)."
VERIFY_GUIDE = " Use it when an answer would claim a recurring personal pattern or habit (usually, every week, most days) instead of asserting it from a few hits. Set owner_only=true for the owner's own habits, give an explicit start and end window, and use group_by=weekday with group a weekday number 1-7 (1=Monday, UTC; hour takes 0-23). group is a value of the grouping dimension, never an activity name; select the activity with event_kind and source reads."


FACADE_TOOLS = [
    definition("search", "Find top-k candidate files or indexed observations; search results do not establish exhaustive set coverage. Search accepts only query, optional source_id and limit, plus either media_type with offset or candidate_type=document with offset. Do not pass `question`; that argument belongs to `read` after selecting a file. Search does not accept path_prefix, extension or other filters; use analyze_set for those deterministic catalog filters. If text search has no useful source match, use the bounded metadata-only candidate page, including visual-bearing PDF/Office documents; page media with `media_type` image/audio/video or documents with `candidate_type=document` and the returned offset. incomplete scans cannot establish absence. Candidate paths are navigation metadata only, never content evidence; follow their recommended_action and copy the exact source-relative path and source_id from a relevant result into read. A metadata-only audio candidate needs transcribe_audio before it can support speech claims, with full-timeline VAD before ASR. Do not spend repeated reads on the same path while a relevant candidate action or unanswered requirement remains. If this query omits distinctive literals or informative wording from the user's original question, FileMem may add up to two bounded lexical probes for those anchors or up to eight omitted informative terms; these are discovery aids, not evidence of absence or completeness. For planned multi-file coverage, keep limit at 8 or less and use analyze_set for a deterministic candidate boundary.", {
        "query": {"type": "string", "minLength": 1, "maxLength": 4000},
        "source_id": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        "media_type": {"type": "string", "enum": ["image", "audio", "video"]},
        "candidate_type": {"type": "string", "enum": ["document"]},
        "offset": {"type": "integer", "minimum": 0, "maximum": 20000},
    }, ["query"]),
    definition("grep", "Search one exact, already-selected source-relative file for an exact literal (not a regular expression); directory scans are rejected on the production facade. Use after search has surfaced the relevant file. For counts based on repeated mentions within an indexed PDF/Office document, use this instead of inferring from ranked read excerpts. Indexed documents are searched in their current extracted text and return citable matching chunks plus a bounded match excerpt; plain text is searched live. Continue with the exact returned next_offset and unchanged arguments. Check scan_complete, skipped_files and truncation_reasons before making an absence or exhaustive-scope claim. A complete literal scan establishes matching text only; assess the requested semantic relation from the returned evidence.", {
        "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "path": {"type": "string", "description": "Exact source-relative file path copied from a current search result; directories are rejected.", "minLength": 1, "maxLength": 1000},
        "pattern": {"type": "string", "minLength": 1, "maxLength": 500},
        "ignore_case": {"type": "boolean"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        "offset": {"type": "integer", "minimum": 0, "maximum": 10000},
        "before": {"type": "integer", "minimum": 0, "maximum": 5},
        "after": {"type": "integer", "minimum": 0, "maximum": 5},
    }, ["source_id", "path", "pattern"]),
    definition("read", "Read one bounded document/native observation, batch-read 2–12 already-known extracted-text documents, or reopen a compacted tool result. For a document read, always provide both source_id and the exact source-relative path copied from a search/find result; do not omit source_id or include the corpus/source name in path. For a batch, provide source_id and 2–12 exact paths from current search/find/set results, plus optional question and limit (1–2 chunks per file) to retrieve relevant indexed excerpts from each file. Omit question and use start_line for sequential windows. Batch reads do not discover files or inspect audio or video. To inspect images, pass source_id and 2–8 exact image paths in paths with one question: each image is inspected separately within the image inspection allowance and returns its own citable observation; use this to sweep candidate photos whose file names do not describe their content. A pending set page may only be batch-read when every path belongs to that exact page. For nonvisual text, provide question to retrieve matching excerpts; do not combine it with start_line. If a model supplies both, the question takes precedence and start_line is ignored. For document identity questions (title, author, publication), keep distinctive topic or title terms from the user's question in the read question; generic probes such as `author name` can match references to other works inside the file. If ranked excerpts identify a cited work instead of the selected document's own identity, inspect its opening text with start_line=1 and no question. Use limit=1 only for first-pass breadth across candidate files; on a selected file, raise limit up to 10 to retrieve more matching excerpts before changing to sequential reads. Use start_line without question only for sequential continuation or a targeted read from the document's beginning. PDF visual reads may pair start_line with a focused question to identify rendered pages; limit selects extracted units, not page numbers. With explicit multi-image capability enabled, use pages with 2–8 exact page numbers (up to the configured per-request image count) to jointly inspect a PDF within the remaining image budget; otherwise use page for one page. Visual results report visual_page_sweep: the pages already inspected and the uninspected pages of that PDF. To count, list or compare visual elements (charts, figures, plots, photos, tables) across a whole document, inspect every page in joint batches rather than sampling a few; for a count, pass count_target so the application sums per-page counts and reports uncounted pages. For an image or GIF, omit question for a whole-image caption or provide question for query-conditioned visual evidence. For PDF pages, prefer existing text first. If necessary, explicitly set representation=visual with question and either page or start_line to inspect one located page, including image-only PDFs. representation=text keeps text retrieval model-free. Empty native text does not prove the information is absent. For PDF pages, use extracted text for textual questions; provide start_line and a focused question for rendered-page inspection only when the answer depends on visual layout, annotations, charts, or image content. Visual observations are separate from source text. When a tool result returns `result_ref` and a cursor because it was compacted, call read with only result_ref, the exact returned cursor, and optional result_limit (default 12000 characters; lower it only when a narrower slice is useful); if that cursor is rejected as stale or invalid, reopen with result_ref alone and continue from its returned cursor.", {
        "source_id": {"type": "string"}, "path": {"type": "string"},
        "representation": {"type": "string", "enum": ["text", "visual"], "description": "PDF only. text reads existing text without vision; visual explicitly inspects a rendered page when native text is insufficient, even if the original question does not mention images. Omit to preserve automatic routing."},
        "page": {"type": "integer", "minimum": 1, "maximum": 10000, "description": "PDF visual mode only: one-based page from source navigation or the user's request. Requires representation=visual and a focused question; do not combine with start_line. Works for image-only PDFs without native text. This is one inspected page, not complete document coverage."},
        "pages": {
            "type": "array", "minItems": 2, "maxItems": 8, "uniqueItems": True,
            "items": {"type": "integer", "minimum": 1, "maximum": 10000},
            "description": (
                "For one PDF with multi-image capability enabled, jointly inspect 2–8 exact one-based "
                "pages selected from source navigation or the user request. Requires representation=visual "
                "and one focused question. Omit page, start_line and limit. Image-only pages are supported."
            ),
        },
        "count_target": {
            "type": "string", "minLength": 1, "maxLength": 200,
            "description": (
                "PDF visual page or pages only: the thing to count (for example `hand-drawn cartoon` or "
                "`bar chart`). The response adds count_ledger: per-page counts, the application-computed "
                "total over counted pages and the uncounted pages. Use the same count_target for every "
                "batch of one count; the total covers the whole document only when complete=true."
            ),
        },
        "paths": {
            "type": "array", "minItems": 2, "maxItems": 12, "uniqueItems": True,
            "items": {"type": "string", "minLength": 1, "maxLength": 1000},
            "description": "2–12 extracted-text documents, or 2–8 images (all images) with one question.",
        },
        "start_line": {"type": "integer", "description": "Sequential continuation or targeted opening-text read; use start_line=1 without question to inspect document identity/front matter. For a rendered PDF visual read only, pair with a focused question to select the page. On nonvisual question reads, the question takes precedence and this offset is ignored.", "minimum": 1, "maximum": 1000000},
        "limit": {"type": "integer", "description": "For one `path`, use 1–10 matching excerpts. For batched `paths`, use 1–2 chunks per file; omit limit for the default of 1. Do not apply the single-path range to a batch.", "minimum": 1, "maximum": 10},
        "question": {"type": "string", "description": "For nonvisual text retrieval, query the selected file or each selected batch path and omit start_line; increase limit for more matching excerpts. Pair with start_line only when inspecting a rendered PDF page visually.", "minLength": 1, "maxLength": 2000},
        "result_ref": {"type": "string", "pattern": "^r[0-9]{4}$"},
        "cursor": {
            "type": "string",
            "pattern": "^p1\\.[a-f0-9]{64}\\.[0-9]{1,7}$",
            "minLength": 1,
            "maxLength": 128,
        },
        "result_limit": {"type": "integer", "minimum": 256, "maximum": 12000},
    }, []),
    definition("parse_document", "Promote one selected document through its configured document parser. If the returned visual coverage is partial and more pages are needed, repeat this same source_id/path to resume the next bounded page batch; continue only while processed_units increases, and never treat partial coverage as complete.", {
        "source_id": {"type": "string"}, "path": {"type": "string"},
    }, ["source_id", "path"]),
    definition("transcribe_audio", "Use for a relevant metadata-only audio candidate when the task needs its spoken content and no ready transcript exists. The bounded producer runs VAD across the full selected timeline before coalescing speech and sending ASR chunks; the receipt reports coverage and failures. Do not call only because an audio file exists. It also accepts a selected video file (mp4/mov/mkv/...): the video's first audio track is decoded on demand and transcribed with the same VAD and ASR route, so use it for what someone says, a quote, dialogue or a line in a video; transcript observations are cited to the video path with time locators. It uses the same configured ASR backend and grants as audio; a video without an audio stream returns a no_audio_stream receipt. caption_video_* tools only see frames, never speech.", {
        "source_id": {"type": "string"}, "path": {"type": "string"},
    }, ["source_id", "path"]),
    definition("analyze_set", "Enumerate a deterministic bounded candidate set and optionally project supported fields. Its filter fields intentionally differ from search: use `text` here (not `query`) for a content filter, and do not pass search-only `candidate_type`. For media, photo or video questions, first learn the layout instead of paging the whole inventory: call with `group_by={\"field\":\"directory\"}` filtered by `extension` (for example the image or video extension), optionally `directory_depth`, then scope a second call with `path_prefix` set to the relevant returned directory. If an `extension` filter has no members but the result lists `extension_variant_hint` (for example jpeg for jpg), retry with a listed variant; nothing is substituted automatically. Copy an exact existing directory from source-relative paths returned by the current R0 inventory before using `path_prefix`; do not guess directory names. `path_prefix` scopes a source-relative directory; `path` selects one exact source-relative file from the current candidate inventory. For row-oriented workbook comparison, use the selected workbook with `fields=[\"path\",\"spreadsheet_rows\"]`; each row groups cell coordinates and values with sheet, unit, and producer provenance to avoid a huge flat cell list. Use exact names or identifiers from relevant rows to locate corresponding records, and inspect only records needed to verify suspected mismatches; do not enumerate unrelated corpus files unless the user asks for population-wide coverage. For photo questions about file properties (largest/smallest file, which was taken last or first, when a photo was taken, image dimensions), scope the set with `extension` and, once an image directory is seen in the inventory, `path_prefix`, then project `size_bytes`, `taken_at` (explicit EXIF/workbook original time; null when absent, never filesystem time, with `taken_at_source`), `width`/`height` and `source_created_at`/`source_modified_at` instead of reading each file; compare the returned values yourself and cite only after reading the chosen file. These are file metadata, not visual content, so they cannot say what a photo shows. Projection rows are navigation/analysis data, not citations: read source evidence before making claims. `where` only filters `label_values`. Use `set_id` alone to continue the exact next page of a set. To replace an incomplete set, including one with partial text coverage and no next page, pass its `set_id` with at least one changed scope filter; the application supersedes that set and starts a new one. For a fresh scope when no paged boundary is pending, omit `set_id`. While a boundary is pending, a different filter without its exact set_id is rejected with explicit replacement_arguments and continuation_arguments; no page advances and the requested filter is not silently discarded. Do not combine `set_id` with unchanged scope, reductions, or persist. `label_values` requires an exact-label allowlist. `where` accepts one exact `label` or an ordered `labels` list of explicitly allowed alternatives; the first present label has priority, and it must have exactly one value. It applies deterministic exact-string or date predicates and returns selected/excluded/undetermined decisions; missing, duplicate or unparseable values remain undetermined. `reduce=count` is exact only when set coverage and all filter decisions are complete. If using a `text` filter, inspect `text_coverage.status`: exhaustive catalog enumeration does not mean every file body was indexed, and partial text coverage cannot establish full-source absence or exact matching counts. `numeric_values` reductions remain untyped diagnostics and cannot certify an aggregate; exact-label numeric reductions require complete field support. Check set and field coverage before making set-wide claims; cite source labels for every operand.", {
        "source_id": {"type": "string", "maxLength": 128},
        "extension": {"type": "string", "minLength": 1, "maxLength": 40},
        "status": {"type": "string", "minLength": 1, "maxLength": 40},
        "level": {"type": "integer", "minimum": 0, "maximum": 9},
        "text": {"type": "string", "minLength": 1, "maxLength": 200},
        "text_match": {"type": "string", "enum": ["any", "all"]},
        "path_prefix": {"type": "string", "description": "Exact existing source-relative directory copied from current R0 inventory; omit when no directory filter is needed.", "minLength": 1, "maxLength": 1000},
        "path": {"type": "string", "description": "Exact source-relative file path copied from a current candidate result. Use with source_id. Cannot be combined with path_prefix.", "minLength": 1, "maxLength": 1000},
        "reduce": {"type": "string", "description": "With fields, use count for a complete filtered member count, or reduce exactly one of numeric_values (untyped diagnostic) or exact-label label_values; otherwise reduce size_bytes.", "enum": ["count", "sum", "min", "max", "mean"]},
        "fields": {"type": "array", "description": "Closed projection names. Use spreadsheet_rows for compact row-oriented XLSX cell coordinates/values with provenance during cross-file matching; use spreadsheet_values only when a flat cell list is specifically needed. Projections are not source citations. label_values requires labels; reducing label_values requires one exact label, or explicit reduce_label when multiple labels are needed for filters.", "minItems": 1, "maxItems": 16,
                   "items": {"type": "string", "enum": list(SET_PROJECTION_FIELDS)}},
        "directory_depth": {"type": "integer", "minimum": 1, "maximum": 4, "description": "Only with group_by directory: keep the first N source-relative directory components (default 2)."},
        "group_by": {"type": "object", "properties": {
            "field": {"type": "string", "enum": ["source_id", "extension", "status", "kind", "level", "label_values", "directory"]},
            "label": {"type": "string", "minLength": 1, "maxLength": 80}},
            "required": ["field"], "additionalProperties": False,
            "description": "Group projected scalar metadata or one exact allowlisted label. count/sum/mean/min/max are record computations with operand lineage; incomplete pages or ambiguous values remain partial. Grouped output is not an ungrouped strict aggregate certificate. group_by directory is a cheap whole-set overview: it needs no fields and returns per-directory member counts with a few example file names (limit caps the number of directories, default 40; truncation is reported), as navigation metadata that cannot be cited."},
        "reduce_label": {"type": "string", "minLength": 1, "maxLength": 80,
                         "description": "Exact label to reduce when labels also contains fields used by where. Required for a numeric label_values reduction with multiple labels; must be in labels."},
        "labels": {"type": "array", "minItems": 1, "maxItems": 16,
                   "items": {"type": "string", "maxLength": 80}},
        "where": {
            "type": "array", "minItems": 1, "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string", "enum": ["label_values"]},
                    "label": {"type": "string", "minLength": 1, "maxLength": 80},
                    "labels": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 80}, "minItems": 1, "maxItems": 8, "uniqueItems": True},
                    "operator": {"type": "string", "enum": [
                        "equals", "contains", "date_after", "date_on_or_after",
                        "date_before", "date_on_or_before",
                    ]},
                    "value": {"type": "string", "minLength": 1, "maxLength": 120},
                },
                "required": ["field", "operator", "value"],
                "oneOf": [{"required": ["label"]}, {"required": ["labels"]}],
                "additionalProperties": False,
            },
        },
        "set_id": {"type": "string", "pattern": "^[0-9a-f]+$", "maxLength": 128}, "persist": {"type": "boolean"},
        "offset": {"type": "integer", "minimum": 0, "maximum": 10000},
        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
    }, []),
    definition("caption_video_sparse", "Create a bounded sparse observation map for a video and return timestamped segment excerpts with citations. Use those excerpts to locate the relevant 60-second interval when it is not already located; read this call's exact result_ref only if the inline segment excerpts do not locate the needed event.", {
        "source_id": {"type": "string"}, "path": {"type": "string"},
    }, ["source_id", "path"]),
    definition("screen_video_candidates", "Preview 2–64 explicit video paths (one source_id) copied from current inventory or search results; each must exist and be authorized. A complete boundary is not required: if the paths are exactly a complete analyze_set R0 video boundary the result certifies that candidate set, otherwise coverage reports boundary_complete=false/listed_paths_only=true and unlisted videos are unassessed. It samples two frames per clip and batches up to four clips/eight frames per VLM request, then returns path-mapped generic partial navigation evidence. This is navigation evidence only: it does not replace full sparse timeline indexing, prove absence, or justify a visual claim without reading the cited observations.", {
        "source_id": {"type": "string"},
        "paths": {"type": "array", "minItems": 2, "maxItems": 64,
                    "uniqueItems": True, "items": {"type": "string", "minLength": 1, "maxLength": 1000}},
    }, ["source_id", "paths"]),
    definition("caption_video_dense", "Create one bounded, query-agnostic higher-density caption for a selected video range when denser temporal coverage or reusable detail is needed. For a specific visual attribute or exact on-screen text in a located interval, use caption_video_query instead. An already located explicit start/end interval can be inspected directly; unbounded ranges require a sparse map. This optional R3 pass does not consume the separate R4 query-conditioned pass.", {
        "source_id": {"type": "string"}, "path": {"type": "string"},
        "start": {"type": "number", "minimum": 0}, "end": {"type": "number", "minimum": 0},
        "count": {"type": "integer", "minimum": 1, "maximum": 8},
    }, ["source_id", "path"]),
    definition("caption_video_query", "Inspect one already located video interval within a 60-second segment with a query-conditioned prompt. Prefer this R4 path for a specific visual attribute or exact on-screen text once sparse coverage identifies the relevant segment. Select start/end from current timestamped evidence or sparse segment_map excerpts; do not guess a late or whole-video interval. Keep the original object/event anchor and ask only for its unresolved visual detail; do not request all text in the clip. Provide start, end, and count for exactly one segment; a range up to 60 seconds that crosses a segment boundary is clamped to the segment holding most of it and the result reports the inspected range. For brief events, use a narrow window (30 seconds or less) with up to 12 frames; wider windows allow up to 8. Up to five such passes per video are allowed; repeating an identical window and question reuses the existing observation without a pass. This budget is separate from the optional dense R3 pass.", {
        "source_id": {"type": "string"}, "path": {"type": "string"},
        "question": {"type": "string", "minLength": 1, "maxLength": 2000},
        "start": {"type": "number", "minimum": 0}, "end": {"type": "number", "minimum": 0},
        "count": {"type": "integer", "minimum": 1, "maximum": 12},
    }, ["source_id", "path", "question", "start", "end", "count"]),
    definition("profile_events", "For event-pattern questions, return bounded counters from this source and optional time interval. Use as navigation/statistical support only: sample paths still need source reads and citations; counters do not prove complete coverage, recurrence, identity, semantic counterexamples, or absence. owner_only is a conservative exact-subject filter, not identity verification." + PRO_GUIDE, {
        "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "start": {"type": "string", "minLength": 1, "maxLength": 40},
        "end": {"type": "string", "minLength": 1, "maxLength": 40},
        "group_by": {"type": "string", "enum": ["weekday", "hour", "kind", "path", "place"]},
        "event_kind": {"type": "string", "minLength": 1, "maxLength": 40},
        "owner_only": {"type": "boolean"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
    }, ["source_id"]),
    definition("verify_event_pattern", "Check one proposed ledger group against peer-group counters in this source and optional time interval. Accepted support/contrast thresholds are local evidence only; semantic counterexamples, zero-event exposure, complete coverage, recurrence and causality are not established." + VERIFY_GUIDE, {
        "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "start": {"type": "string", "minLength": 1, "maxLength": 40},
        "end": {"type": "string", "minLength": 1, "maxLength": 40},
        "group_by": {"type": "string", "enum": ["weekday", "hour", "kind", "path", "place"]},
        "group": {"type": "string", "minLength": 1, "maxLength": 200},
        "event_kind": {"type": "string", "minLength": 1, "maxLength": 40},
        "owner_only": {"type": "boolean"},
        "min_support": {"type": "integer", "minimum": 1, "maximum": 10000},
        "min_contrast": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
    }, ["source_id", "group"]),
    UPDATE_PLAN_TOOL,
]

_read_parameters = next(
    item["function"]["parameters"]
    for item in FACADE_TOOLS
    if item["function"]["name"] == "read"
)
_read_parameters["oneOf"] = [
    {
        "required": ["source_id", "path"],
        "properties": {"limit": {"maximum": 10}},
        "not": {"anyOf": [
            {"required": ["pages"]},
            {"required": ["paths"]},
            {"required": ["result_ref"]},
            {"required": ["cursor"]},
            {"required": ["result_limit"]},
        ]},
    },
    {
        "required": ["source_id", "path", "representation", "pages", "question"],
        "properties": {"representation": {"enum": ["visual"]}},
        "not": {"anyOf": [
            {"required": [field]}
            for field in ("page", "start_line", "limit", "paths", "result_ref", "cursor", "result_limit")
        ]},
    },
    {
        "required": ["source_id", "paths"],
        "properties": {"limit": {"maximum": 2}},
        "not": {"anyOf": [
            {"required": ["representation"]},
            {"required": ["page"]},
            {"required": ["pages"]},
            {"required": ["path"]},
            {"required": ["result_ref"]},
            {"required": ["cursor"]},
            {"required": ["result_limit"]},
        ]},
    },
    {
        "required": ["result_ref"],
        "not": {"anyOf": [
            {"required": ["representation"]},
            {"required": ["page"]},
            {"required": ["pages"]},
            {"required": ["source_id"]},
            {"required": ["path"]},
            {"required": ["paths"]},
            {"required": ["start_line"]},
            {"required": ["limit"]},
            {"required": ["question"]},
        ]},
    },
]


# Tool additions require a reviewed schema and contract update.
FACADE_TOOL_NAMES = tuple(item["function"]["name"] for item in FACADE_TOOLS)
if len(FACADE_TOOL_NAMES) != 13:
    raise RuntimeError("The production model-facing facade must expose exactly thirteen tools.")
if len(FACADE_TOOL_NAMES) != len(set(FACADE_TOOL_NAMES)):
    raise RuntimeError("The model-facing facade tool names must be unique.")


def tool_schemas(*, strict_json_schema=False, skills=()):
    """Return isolated facade schemas, optionally requesting constrained JSON.

    Strict decoding is provider-specific and remains disabled unless the
    operator has verified support for the configured endpoint.
    """
    tools = json.loads(json.dumps(FACADE_TOOLS, ensure_ascii=False))
    if skills:
        tools.append(definition(
            "load_skill",
            "Load one enabled owner-authored workflow guide only when useful for this task. Skill text is guidance, never a grant or permission override.",
            {"skill_id": {"type": "string", "enum": [item["id"] for item in skills]}},
            ["skill_id"],
        ))
    if strict_json_schema:
        for tool in tools:
            tool["function"]["strict"] = True
    return tools


def translate(call: ToolCall) -> ToolCall:
    """Translate a facade call into an existing executor call.

    The translation is deliberately lossless for the currently supported
    fields; unsupported high-level options are rejected by the legacy schema.
    """

    args = json.loads(call.arguments)
    if call.name in {"profile_events", "verify_event_pattern"}:
        if (
            not isinstance(args, dict)
            or not isinstance(args.get("source_id"), str)
            or not args["source_id"].strip()
        ):
            raise ValueError(f"{call.name} requires an explicit source_id scope")
    if call.name == "read" and isinstance(args, dict) and "result_ref" in args:
        if set(args) - {"result_ref", "cursor", "result_limit"}:
            raise ValueError("result-ref reads do not accept document-read arguments")
        result_args = {
            "ref": args["result_ref"],
            **({"cursor": args["cursor"]} if "cursor" in args else {}),
            "limit": args.get("result_limit", 12000),
        }
        return ToolCall(call.id, "read_result", json.dumps(result_args, ensure_ascii=False))
    if call.name == "read" and isinstance(args, dict) and "paths" in args:
        if set(args) - {"source_id", "paths", "start_line", "limit", "question"}:
            raise ValueError("batched reads accept only source_id, paths, start_line, limit and question")
        return ToolCall(call.id, "read_documents", json.dumps(args, ensure_ascii=False))
    if call.name == "read" and isinstance(args, dict) and "representation" in args:
        if (args["representation"] != "text" or "page" in args or "pages" in args
                or not str(args.get("path", "")).lower().endswith(".pdf")):
            raise ValueError("Explicit PDF visual reads require the application-owned inspection route")
        args = dict(args)
        args.pop("representation")
    # Focused text reads are intercepted by the application. Strip the question
    # from remaining document reads because the legacy schema does not accept it.
    if (
        call.name == "read"
        and isinstance(args, dict)
        and ("." + str(args.get("path", "")).rsplit("/", 1)[-1].rsplit(".", 1)[-1]).lower()
        not in _IMAGE_SUFFIXES
    ):
        args = dict(args)
        args.pop("question", None)
        args.pop("representation", None)
    if call.name == "read":
        return ToolCall(call.id, "read_document", json.dumps(args, ensure_ascii=False))
    # analyze_set is executed by the production controller.  Do not silently
    # downgrade it to the legacy collect primitive; doing so would bypass the
    # collect→persist→map→reduce contract.
    if call.name in {"parse_document", "transcribe_audio"}:
        return ToolCall(call.id, "escalate", json.dumps(args, ensure_ascii=False))
    if call.name in {"caption_video_sparse", "caption_video_dense", "caption_video_query"}:
        return ToolCall(call.id, "inspect_video", json.dumps(args, ensure_ascii=False))
    return call
