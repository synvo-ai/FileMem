"""The legacy model-facing tool schemas: descriptive JSON, validated locally."""

from filemem.harness.contracts import SET_PROJECTION_FIELDS, VIDEO_MEMORY_CURSOR_PATTERN, definition
from filemem.harness.plan_schema import UPDATE_PLAN_TOOL


TOOLS = [
    definition(
        "recall_observations",
        "Recall previously read query-agnostic indexed observations, by query OR stable observation_id (om_...). Revalidates current source access and versions, returns current-turn citations and locus. No model call, no generated-answer memory; empty is not proof of absence.",
        {"query": {"type": "string", "minLength": 1, "maxLength": 4000},
         "observation_id": {"type": "string", "pattern": "^om_[a-f0-9]{64}$"},
         "source_id": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 10}}, [],
    ),
    definition(
        "certify",
        "Check representation capability for a claim type against current labels; TEXT-VERBATIM additionally requires an exact quote. This does NOT verify factual entailment; strict answer publication performs a separate support check. Unsupported representation or set coverage stays unmet.",
        {"claim_type": {"type": "string"},
         "labels": {"type": "array", "minItems": 1, "maxItems": 12, "uniqueItems": True, "items": {"type": "integer", "minimum": 1}},
         "quote": {"type": "string", "minLength": 1, "maxLength": 1000}}, ["claim_type", "labels"],
    ),
    definition(
        "read_native_units",
        "Read bounded live-valid native extraction units for one permitted indexed file. Returns unit IDs, page/slide/sheet/cell/message/time locators, deterministic fields, extractor provenance, warnings and text. Native-unit rows are structured observations, not numbered citations; use read_document or search for citable evidence. The source-relative path is rechecked live and no raw file bytes are returned.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        ["source_id"],
    ),
    definition(
        "read_document",
        "Read indexed extracted text, including PDF text layers, DOCX, EML, PPTX and WAV ASR transcripts, by source_id and source-relative path. Returns document_status with file-specific extraction state and safe recovery guidance when text is unavailable. Check this before claiming a transcript is absent. start_line addresses extracted lines, limit is chunks (1–10, default 5). Each evidence item also carries a native locator (page/slide/sheet/message/time) when known and a deterministic certifies list of claim types its representation can support (page/part/slide/time markers are also in evidence text); no OCR. This tool never retries ingestion or uploads data.",
        {
            "source_id": {"type": "string"},
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        ["source_id"],
    ),
    definition(
        "read_documents",
        "Read a small extracted-text range from 1–12 known indexed documents in one source, or supply question to select relevant indexed excerpts per file. Use after find/ls has identified the exact paths. Returns per-document status, partial coverage and citable evidence; structured Office documents also include bounded native_units rows as non-citable observations. Bind final claims with citable evidence. start_line defaults to 1 for sequential reads; question takes precedence over start_line. limit is 1–2 chunks per document. It never discovers files, retries ingestion or uploads data.",
        {
            "source_id": {"type": "string"},
            "paths": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": 1000},
                "minItems": 1,
                "maxItems": 12,
                "uniqueItems": True,
            },
            "start_line": {"type": "integer", "minimum": 1},
            "limit": {"type": "integer", "minimum": 1, "maximum": 2},
            "question": {"type": "string", "minLength": 1, "maxLength": 2000},
        },
        ["source_id", "paths"],
    ),
    definition(
        "read_result",
        "List retained tool result references when ref is omitted, or reopen by session-local rNNNN ID. Large results return JSON text fragments with current citation bindings; follow next_cursor to read more. limit bounds fragment characters (default 4000, range 256–12000); request a smaller limit only when a narrower slice is useful. No arbitrary paths.",
        {
            "ref": {"type": "string", "pattern": "^r[0-9]{4}$"},
            "cursor": {"type": "string", "maxLength": 80},
            "limit": {"type": "integer", "minimum": 256, "maximum": 12000},
        },
        [],
    ),
    *[
        definition(
            name,
            description,
            {
                "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
                "path": {"type": "string", "minLength": 1, "maxLength": 1000},
                **(
                    {
                        "start_line": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 1000000,
                        },
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                    }
                    if name == "read_file"
                    else {}
                ),
                **(
                    {
                        "pattern": {"type": "string", "minLength": 1, "maxLength": 500},
                        "ignore_case": {"type": "boolean"},
                        "recursive": {"type": "boolean"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                        "offset": {"type": "integer", "minimum": 0, "maximum": 10000},
                        "before": {"type": "integer", "minimum": 0, "maximum": 5},
                        "after": {"type": "integer", "minimum": 0, "maximum": 5},
                        "glob": {"type": "string", "minLength": 1, "maxLength": 200},
                    }
                    if name == "grep"
                    else {}
                ),
                **(
                    {
                        "glob": {"type": "string", "minLength": 1, "maxLength": 200},
                        "type": {"type": "string", "enum": ["file", "dir", "any"]},
                        "max_depth": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 7,
                        },
                        "min_size": {"type": "integer", "minimum": 0},
                        "modified_after": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 40,
                        },
                        "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                        "offset": {"type": "integer", "minimum": 0, "maximum": 10000},
                    }
                    if name == "find"
                    else {}
                ),
            },
            ["pattern"] if name == "grep" else [],
        )
        for name, description in (
            (
                "read_file",
                "Read a permitted live UTF-8 file by source-relative path, without indexing first. Returns cited lines; start_line defaults to 1, limit to 100 (maximum 200). Output is bounded and reports truncation. No binary formats or execution.",
            ),
            (
                "ls",
                "List permitted live files with size and mtime_ns, or list sources when no source/current directory is selected. Paths are source-relative. Bounded results report truncation.",
            ),
            (
                "cd",
                "Select a source and relative directory for this chat only. No process-wide chdir or shell. Omit source_id to navigate relative to the current directory.",
            ),
            (
                "grep",
                "Find exact literal text (not regex or shell) under a path: names, numbers, IDs, codes. Plain-text files are read live; PDF, DOCX, PPTX, XLSX, EML, image and audio files are searched in their indexed extracted text, returning the whole matching chunk plus match_excerpt. Use one short distinctive literal per call. Optional glob filters source-relative file paths; before/after add 0–5 context lines. limit is 1–20 matching lines, offset skips matches (0–10000); follow next_offset with unchanged arguments. Each page rescans live files within fixed scan budgets; narrow path/glob when scan limits stop progress. Returns cited ranges, match_line, original match columns, clipped-line offsets and explicit coverage. Defaults to recursive and case-sensitive.",
            ),
            (
                "find",
                "Discover permitted live files and directories recursively by name and path without reading file contents. Returns name-sorted source-relative metadata rows (path, kind, size_bytes, mtime_ns, depth). Optional case-sensitive glob, type file/dir/any, max_depth 0–7, min_size, modified_after (ISO-8601) and offset paging. Bounded and metadata-only: rows are not file-content citations. Not the index.",
            ),
        )
    ],
    definition(
        "escalate",
        "Bring one permitted indexed file to its full extraction layer on demand by running the path-scoped index for that single source-relative regular file. Returns only document_status (state, level, reason) to report extraction state; it never returns file content and is not a citation. Model-assisted layers still require their own configured grant.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
        },
        ["source_id", "path"],
    ),
    definition(
        "inspect_image",
        "Ask the configured vision model about one permitted image, one rendered PDF page (page required for PDFs), or one explicitly selected image attachment in an EML (attachment is its MIME locator, e.g. mime:1.2). Returns a bounded model observation as citable evidence with a native locator (a model-generated VISUAL-ATTR observation, not source text); it never returns raw file bytes. Slow (can take minutes per page/attachment): use only on a specific candidate identified from extracted evidence. Requires a configured vision backend; optional question focuses the observation. `region` selects one normalized crop; `regions` selects up to four crops and returns separate observations/locators, with no claim about omitted regions.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "page": {"type": "integer", "minimum": 1, "maximum": 1000},
            "attachment": {"type": "string", "minLength": 6, "maxLength": 200},
            "question": {"type": "string", "minLength": 1, "maxLength": 2000},
            "region": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 4, "maxItems": 4},
            "regions": {
                "type": "array", "minItems": 1, "maxItems": 4,
                "items": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 4, "maxItems": 4},
            },
        },
        ["source_id", "path"],
    ),
    definition(
        "inspect_video",
        "Ask the configured vision model about a few sampled frames of one permitted video to deep-dive visual content over time. Frames are extracted by an external decoder at requested times or across a start/end range, and returned as a bounded model observation with native video:{t}s locators, as citable evidence (not source text); the result reports requested/processed/omitted timestamps and never returns raw frame bytes. Requires a configured vision backend, an external decoder and a source-relative video path; optional question focuses the observation. Inspect sparsely first (a timestamp list, or start/end with a small count) and inspect more or denser times only if needed; fps is optional (a density convenience, clamped to 0.5-2 frames/second). Generic inspections are cached per file version/model/prompt, so re-inspecting the same times reuses prior observations instead of calling the model again.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "question": {"type": "string", "minLength": 1, "maxLength": 2000},
            "times": {
                "type": "array",
                "items": {"type": "number", "minimum": 0},
                "minItems": 1,
                "maxItems": 8,
            },
            "start": {"type": "number", "minimum": 0},
            "end": {"type": "number", "minimum": 0},
            "fps": {"type": "number", "exclusiveMinimum": 0},
            "count": {"type": "integer", "minimum": 1, "maximum": 8},
        },
        ["source_id", "path"],
    ),
    definition(
        "scan_video_keyframes",
        "Return a bounded keyframe timestamp map for one permitted video without decoding pixels or calling a model. Use the timestamps as seek candidates for inspect_video; the map is not a scene-complete index and does not prove events or absence.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 32},
        },
        ["source_id", "path"],
    ),
    definition(
        "plan_escalation",
        "Plan how to satisfy a claim type with indexed evidence. Runs a bounded lexical search for the query and reports whether the current live evidence already certifies the claim type; if not, lists documents that could be raised to a higher layer (escalate_local/escalate_model), specific PDF pages with embedded images to read with inspect_image and that page (inspect_image_page, for NUMERIC-TABLE/VISUAL-ATTR/VISUAL-COMPARE), or that cannot be resolved locally (blocked). It performs no extraction, reads no file bodies and never certifies factual support; use escalate to actually raise a listed candidate.",
        {
            "query": {"type": "string", "minLength": 1, "maxLength": 4000},
            "claim_type": {"type": "string", "minLength": 1, "maxLength": 40},
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
        },
        ["query", "claim_type"],
    ),
    definition(
        "collect",
        "Build a bounded deterministic evidence SET over local index metadata (file extension, status, level, modified time, event kind or owner-only entity guard; optionally text present in indexed extracted text) and return one page plus a coverage receipt. `exhaustive` means the catalog boundary was scanned; for a text filter, also inspect `text_coverage.status`, because metadata-only, partial, failed or unknown files may have unindexed body text and the current lexical matches cannot establish full-source absence/counts. Use exact-set aggregates and 'none in this scope' only when the relevant coverage is complete; never pass an exhaustive flag or claim completeness yourself. Optional reduce (sum/mean/min/max over size_bytes) returns an operand-referenced numeric reduction. Members are metadata, not file content and not citations. Page with the returned next_offset and pass expect_generation to detect a changed index. Set persist=true to store the set durably; reuse it later by passing set_id alone. owner_only uses configured identity.owner mentions and is not identity verification.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "extension": {"type": "string", "minLength": 1, "maxLength": 40},
            "status": {"type": "string", "minLength": 1, "maxLength": 40},
            "level": {"type": "integer", "minimum": 0, "maximum": 9},
            "event_kind": {"type": "string", "minLength": 1, "maxLength": 40},
            "modified_after": {"type": "string", "minLength": 1, "maxLength": 40},
            "modified_before": {"type": "string", "minLength": 1, "maxLength": 40},
            "text": {"type": "string", "minLength": 1, "maxLength": 200},
            "reduce": {"type": "string", "enum": ["sum", "mean", "min", "max"]},
            "offset": {"type": "integer", "minimum": 0, "maximum": 10000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            "expect_generation": {"type": "integer", "minimum": 0},
            "persist": {"type": "boolean"},
            "set_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "owner_only": {"type": "boolean"},
        },
        [],
    ),
    definition(
        "map_extract",
        "Project a persisted collect set into a bounded typed table and carry its boundary certificate. `where` accepts one exact `label` or an ordered `labels` list of explicitly allowed alternatives; the first present label has priority, and it must have exactly one value. Date comparisons parse source values, retain selected/excluded/undetermined reasons, and never treat missing or ambiguous fields as a non-match. `reduce=count` is exact only when the set and every predicate decision are complete. Exact-label label_values numeric reductions still require one numeric match per member; untyped numeric_values reductions are diagnostic. No caller code runs.",
        {
            "set_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "fields": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": list(SET_PROJECTION_FIELDS),
                },
                "minItems": 1,
                "maxItems": 16,
                "uniqueItems": True,
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            "reduce": {"type": "string", "enum": ["count", "sum", "mean", "min", "max"]},
            "labels": {
                "type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 80},
                "minItems": 1, "maxItems": 16, "uniqueItems": True,
            },
            "where": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "field": {"type": "string", "enum": ["label_values"]},
                        "label": {"type": "string", "minLength": 1, "maxLength": 80},
                        "labels": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1, "maxLength": 80},
                            "minItems": 1, "maxItems": 8, "uniqueItems": True,
                        },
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
        },
        ["set_id", "fields"],
    ),
    definition(
        "profile_events",
        "Profile readable deterministic event-ledger counters by weekday, UTC hour, event kind, source-relative path or literal parser-supplied place. Each group includes support, other_group_count and share over eligible event rows; counterexamples are unavailable unless independently verified. Results are bounded pattern support, not proof of absence, recurrence, identity or complete totals. owner_only includes only exact subject_entity matches from chat speakers or single-actor CSV rows; file-level mentions, email participants and calendar attendees do not attribute an event to the owner, and non-owner or unassigned rows are reported separately." + " Use it for claims about recurring personal patterns or habits: owner_only=true for the owner's own habits, an explicit start/end window, and group_by=weekday (groups are weekday numbers 1-7, 1=Monday, UTC).",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "start": {"type": "string", "minLength": 1, "maxLength": 40},
            "end": {"type": "string", "minLength": 1, "maxLength": 40},
            "group_by": {"type": "string", "enum": ["weekday", "hour", "kind", "path", "place"]},
            "event_kind": {"type": "string", "minLength": 1, "maxLength": 40},
            "owner_only": {"type": "boolean"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200},
        },
        [],
    ),
    definition(
        "verify_event_pattern",
        "Test one proposed event pattern against peer-group baseline using closed ledger counters (weekday, UTC hour, kind, path or literal place). Returns support, other-group count, peer mean, contrast and thresholded accepted; semantic counterexamples and zero-event exposure are unavailable. Accepted is local bounded support, not recurrence, causality or absence proof." + " Use it when an answer would claim a recurring personal pattern or habit (usually, every week, most days) instead of asserting it from a few hits. Set owner_only=true for the owner's own habits, give an explicit start and end window, and use group_by=weekday with group a weekday number 1-7 (1=Monday, UTC; hour takes 0-23). group is a value of the grouping dimension, never an activity name; select the activity with event_kind and source reads.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "start": {"type": "string", "minLength": 1, "maxLength": 40},
            "end": {"type": "string", "minLength": 1, "maxLength": 40},
            "group_by": {"type": "string", "enum": ["weekday", "hour", "kind", "path", "place"]},
            "group": {"type": "string", "minLength": 1, "maxLength": 200},
            "event_kind": {"type": "string", "minLength": 1, "maxLength": 40},
            "owner_only": {"type": "boolean"},
            "min_support": {"type": "integer", "minimum": 1, "maximum": 10000},
            "min_contrast": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
        },
        ["group"],
    ),
    definition(
        "video_frontier",
        "Return bounded unwatched windows for one indexed video based on persisted temporal-memory nodes. This is metadata-only frontier planning: it does not decode pixels, call a model or prove that an event is absent.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 32},
            "window": {"type": "number", "exclusiveMinimum": 0, "maximum": 600},
        },
        ["source_id", "path"],
    ),
    definition(
        "watch_video",
        "Watch one bounded video window at a coarse frame rate and persist its timestamped observations as a temporal memory node. This covers only the requested window; it is not proof about unwatched video.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "start": {"type": "number", "minimum": 0},
            "end": {"type": "number", "exclusiveMinimum": 0},
            "fps": {"type": "number", "exclusiveMinimum": 0},
            "count": {"type": "integer", "minimum": 1, "maximum": 8},
        },
        ["source_id", "path"],
    ),
    definition(
        "search_video_memory",
        "Search a bounded page of at most 512 persisted temporal nodes for one video source version. Follow next_cursor with unchanged source_id, path and query even on an empty page. Each page returns only its local top-k matches and reports omissions; results locate watched intervals, never exhaustive coverage or absence.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "query": {"type": "string", "minLength": 1, "maxLength": 4000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            "cursor": {"type": "string", "minLength": 1, "maxLength": 320,
                       "pattern": "^" + VIDEO_MEMORY_CURSOR_PATTERN + "$"},
        },
        ["source_id", "path", "query"],
    ),
    definition(
        "revisit_video",
        "Revisit one temporal memory node at a denser rate with a question focus, then persist a refined child node. The result remains bounded to the parent interval.",
        {
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "path": {"type": "string", "minLength": 1, "maxLength": 1000},
            "node_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "question": {"type": "string", "minLength": 1, "maxLength": 2000},
            "fps": {"type": "number", "exclusiveMinimum": 0},
            "count": {"type": "integer", "minimum": 1, "maximum": 8},
        },
        ["source_id", "path", "node_id", "question"],
    ),
    definition(
        "search",
        "Search approved indexed files across every approved source (no source_id). Use for file questions; returns located evidence with citation labels. Refine the query if needed.",
        {
            "query": {"type": "string", "minLength": 1, "maxLength": 4000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        ["query"],
    ),
    definition(
        "search_catalog",
        "Search indexed file and event metadata only: source-relative paths, extensions, statuses, levels, event kinds, summaries and timestamps. Each row reports matched_fields. It never searches extracted content and returns metadata rows without content citations; empty results do not prove absence.",
        {
            "query": {"type": "string", "minLength": 1, "maxLength": 200},
            "source_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            "offset": {"type": "integer", "minimum": 0, "maximum": 10000},
        },
        ["query"],
    ),
    definition(
        "read_evidence",
        "Read an evidence ID already returned by search, grep, ls or read_file in this turn. Never accepts a filesystem path.",
        {"evidence_id": {"type": "string"}},
        ["evidence_id"],
    ),
    definition(
        "lookup_memory",
        "Find explicit owner notes/preferences relevant to a query. These are owner assertions, not file evidence.",
        {
            "query": {"type": "string", "minLength": 1, "maxLength": 4000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        },
        ["query"],
    ),
    UPDATE_PLAN_TOOL,
]
