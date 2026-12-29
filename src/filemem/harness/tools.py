"""Allowlisted read-only tools; JSON schemas are descriptive, validation is local."""

import json
import re
from dataclasses import replace

from filemem.errors import FileMemError
from filemem.harness.contracts import SET_PROJECTION_FIELDS, VIDEO_MEMORY_CURSOR_PATTERN, ToolCall
from filemem.harness.tool_schemas import TOOLS


ARGUMENTS = {
    tool["function"]["name"]: set(tool["function"]["parameters"]["properties"])
    for tool in TOOLS
}
# Canonical facade promotion names are accepted at the executor boundary too.
# They are intentionally absent from ``TOOLS`` (and therefore are not exposed
# on the legacy model surface), but an in-flight model snapshot may still emit
# them after a workspace is migrated.
ARGUMENTS.update({
    "parse_document": {"source_id", "path"},
    "transcribe_audio": {"source_id", "path"},
})
LIMITS = {
    tool["function"]["name"]: tool["function"]["parameters"]["properties"]["limit"]["maximum"]
    for tool in TOOLS
    if "maximum" in tool["function"]["parameters"]["properties"].get("limit", {})
}


def clamp_limit(call):
    """Lower an over-maximum integer limit to the schema bound, with a notice."""
    try:
        args = json.loads(call.arguments)
    except (TypeError, ValueError, RecursionError):
        return call, None
    maximum = LIMITS.get(call.name)
    if (
        not isinstance(args, dict)
        or maximum is None
        or type(args.get("limit")) is not int
        or args["limit"] <= maximum
    ):
        return call, None
    requested, args["limit"] = args["limit"], maximum
    return (
        replace(call, arguments=json.dumps(args)),
        f"limit {requested} exceeds the {call.name} maximum; used {maximum}.",
    )


def repair_plan_call(call):
    """Normalize unambiguous update_plan formatting slips, with a notice.

    Only shape is repaired: a JSON-encoded obligations list is decoded, text
    over its documented bound is cut at the bound and duplicate or surplus
    list entries are dropped. Statuses, routes, labels' meaning and every
    unknown field are left for the normal validator to reject.
    """
    if call.name != "update_plan":
        return call, None
    try:
        args = json.loads(call.arguments)
    except (TypeError, ValueError, RecursionError):
        return call, None
    if not isinstance(args, dict):
        return call, None
    notes = []
    obligations = args.get("obligations")
    if isinstance(obligations, str):
        try:
            decoded = json.loads(obligations)
        except (ValueError, RecursionError):
            decoded = None
        if isinstance(decoded, list):
            args["obligations"] = obligations = decoded
            notes.append("obligations was a JSON string; decoded as a list")
    if isinstance(obligations, list):
        for item in obligations:
            if not isinstance(item, dict):
                continue
            for key, limit in (("claim", 200), ("scope", 200)):
                value = item.get(key)
                if isinstance(value, str) and len(value) > limit:
                    item[key] = value[: limit - 1].rstrip() + "…"
                    notes.append(f"{key} shortened to {limit} characters")
            gaps = item.get("gaps")
            if isinstance(gaps, list):
                fixed = [
                    gap[:199].rstrip() + "…" if isinstance(gap, str) and len(gap) > 200 else gap
                    for gap in gaps
                ][:12]
                if fixed != gaps:
                    item["gaps"] = fixed
                    notes.append("gaps shortened to the documented bounds")
            for key in ("support_labels", "counterevidence_labels"):
                labels = item.get(key)
                if isinstance(labels, list) and all(type(x) is int for x in labels):
                    unique = list(dict.fromkeys(labels))[:12]
                    if unique != labels:
                        item[key] = unique
                        notes.append(f"{key} deduplicated")
    if not notes:
        return call, None
    return (
        replace(call, arguments=json.dumps(args, ensure_ascii=False)),
        "update_plan: " + "; ".join(dict.fromkeys(notes)) + ".",
    )


def validate_call(call):
    if (
        not isinstance(call, ToolCall)
        or not isinstance(call.arguments, str)
        or len(call.arguments) > 16000
    ):
        raise FileMemError("Invalid tool call.", "invalid_tool", 2)
    try:
        args = json.loads(call.arguments)
    except (ValueError, RecursionError) as exc:
        raise FileMemError(
            "Tool arguments must be a JSON object.", "invalid_tool", 2
        ) from exc
    if not isinstance(args, dict):
        raise FileMemError("Tool arguments must be a JSON object.", "invalid_tool", 2)
    allowed = ARGUMENTS.get(call.name)
    unexpected = sorted(set(args) - allowed) if allowed is not None else []
    if unexpected:
        raise FileMemError(
            f"{call.name} does not accept {', '.join(name[:40] for name in unexpected[:5])}. "
            f"Allowed arguments: {', '.join(sorted(allowed))}.",
            "invalid_tool",
            2,
        )
    if call.name == "recall_observations":
        if (("query" in args) == ("observation_id" in args)
                or ("query" in args and (not isinstance(args["query"], str) or not 1 <= len(args["query"]) <= 4000))
                or ("observation_id" in args and (not isinstance(args["observation_id"], str) or not re.fullmatch(r"om_[a-f0-9]{64}", args["observation_id"])))
                or type(args.get("limit", 5)) is not int or not 1 <= args.get("limit", 5) <= 10
                or ("source_id" in args and (not isinstance(args["source_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", args["source_id"])))):
            raise FileMemError("Recall requires query OR observation_id and limit 1–10.", "invalid_tool", 2)
    elif call.name == "certify":
        labels = args.get("labels")
        if (not isinstance(args.get("claim_type"), str) or not 1 <= len(args["claim_type"]) <= 40
                or not isinstance(labels, list) or not 1 <= len(labels) <= 12
                or any(type(label) is not int or label < 1 for label in labels) or len(set(labels)) != len(labels)
                or ("quote" in args and (not isinstance(args["quote"], str) or not args["quote"].strip() or len(args["quote"]) > 1000))):
            raise FileMemError("Certification requires a claim type, unique current labels and optional exact quote.", "invalid_tool", 2)
    elif call.name == "read_result":
        if set(args) - {"ref", "cursor", "limit"} or (
            "ref" in args
            and (
                not isinstance(args["ref"], str)
                or not re.fullmatch(r"r[0-9]{4}", args["ref"])
            )
        ):
            raise FileMemError(
                "Use a session-local result ref such as r0001.", "invalid_tool", 2
            )
        if (
            (set(args) & {"cursor", "limit"} and "ref" not in args)
            or type(args.get("limit", 4000)) is not int
            or not 256 <= args.get("limit", 4000) <= 12000
            or (
                "cursor" in args
                and (
                    not isinstance(args["cursor"], str)
                    or not re.fullmatch(r"p1\.[a-f0-9]{64}\.[0-9]{1,7}", args["cursor"])
                )
            )
        ):
            raise FileMemError(
                "Paging requires a ref, limit 256–12000 and the returned next_cursor.",
                "invalid_tool",
                2,
            )
    elif call.name in {"read_document", "read_documents"}:
        paths = args.get("paths")
        batch_invalid = call.name == "read_documents" and (
            set(args) - {"source_id", "paths", "start_line", "limit", "question"}
            or not isinstance(paths, list)
            or not 1 <= len(paths) <= 12
            or any(
                not isinstance(path, str) or not 1 <= len(path) <= 1000
                for path in paths
            )
            or len(set(paths)) != len(paths)
            or type(args.get("limit", 1)) is not int
            or not 1 <= args.get("limit", 1) <= 2
            or ("question" in args and (
                not isinstance(args["question"], str)
                or not args["question"].strip()
                or len(args["question"]) > 2000
            ))
        )
        if (
            batch_invalid
            or (
                call.name == "read_document"
                and (
                    set(args) - {"source_id", "path", "start_line", "limit"}
                    or not isinstance(args.get("path", "."), str)
                    or not 1 <= len(args.get("path", ".")) <= 1000
                    or type(args.get("limit", 5)) is not int
                    or not 1 <= args.get("limit", 5) <= 10
                )
            )
            or not isinstance(args.get("source_id"), str)
            or not re.fullmatch(r"[a-f0-9]{32}", args["source_id"])
            or type(args.get("start_line", 1)) is not int
            or not 1 <= args.get("start_line", 1) <= 1000000
        ):
            raise FileMemError(
                "read_document requires one relative path and limit 1–10; read_documents requires 1–12 unique paths and limit 1–2.",
                "invalid_tool",
                2,
            )
    elif call.name == "read_native_units":
        if (
            set(args) - {"source_id", "path", "limit"}
            or "source_id" not in args
            or not isinstance(args["source_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args["source_id"])
            or not isinstance(args.get("path", "."), str)
            or not 1 <= len(args.get("path", ".")) <= 1000
            or any(c in args.get("path", ".") for c in ("\x00", "\\"))
            or args.get("path", ".").startswith(("/", "~"))
            or ".." in args.get("path", ".").split("/")
            or type(args.get("limit", 100)) is not int
            or not 1 <= args.get("limit", 100) <= 100
        ):
            raise FileMemError(
                "read_native_units requires a source_id, relative path and limit 1–100.",
                "invalid_tool",
                2,
            )
        args.setdefault("path", ".")
        args.setdefault("limit", 100)
    elif call.name in {"ls", "cd", "grep", "read_file", "find"}:
        fields = {"source_id", "path"}
        if call.name == "find":
            fields |= {
                "glob", "type", "max_depth", "min_size",
                "modified_after", "limit", "offset",
            }
            if (
                type(args.get("max_depth", 3)) is not int
                or not 0 <= args.get("max_depth", 3) <= 7
                or type(args.get("limit", 50)) is not int
                or not 1 <= args.get("limit", 50) <= 200
                or type(args.get("offset", 0)) is not int
                or not 0 <= args.get("offset", 0) <= 10000
                or args.get("type", "file") not in {"file", "dir", "any"}
                or (
                    "min_size" in args
                    and (type(args["min_size"]) is not int or args["min_size"] < 0)
                )
                or (
                    "modified_after" in args
                    and (
                        not isinstance(args["modified_after"], str)
                        or not 1 <= len(args["modified_after"]) <= 40
                        or any(
                            c in args["modified_after"] for c in ("\x00", "\n", "\r")
                        )
                    )
                )
                or (
                    "glob" in args
                    and (
                        not isinstance(args["glob"], str)
                        or not 1 <= len(args["glob"]) <= 200
                        or any(c in args["glob"] for c in ("\x00", "\\", "\n", "\r"))
                        or args["glob"].startswith(("/", "~"))
                        or ".." in args["glob"].split("/")
                    )
                )
            ):
                raise FileMemError(
                    "find requires type file/dir/any, max_depth 0–7, limit 1–200, offset 0–10000 and a relative glob.",
                    "invalid_tool",
                    2,
                )
        if call.name == "grep":
            fields |= {
                "pattern", "ignore_case", "recursive", "limit",
                "offset", "before", "after", "glob",
            }
            if (
                any(
                    type(args.get(key, 0)) is not int
                    or not 0 <= args.get(key, 0) <= maximum
                    for key, maximum in (("offset", 10000), ("before", 5), ("after", 5))
                )
                or (
                    "glob" in args
                    and (
                        not isinstance(args["glob"], str)
                        or not 1 <= len(args["glob"]) <= 200
                        or any(c in args["glob"] for c in ("\x00", "\\", "\n", "\r"))
                        or args["glob"].startswith(("/", "~"))
                        or ".." in args["glob"].split("/")
                    )
                )
            ):
                raise FileMemError(
                    "grep requires offset 0–10000, before/after 0–5 and a relative file glob.",
                    "invalid_tool", 2,
                )
        if call.name == "read_file":
            fields |= {"start_line", "limit"}
            if (
                type(args.get("start_line", 1)) is not int
                or not 1 <= args.get("start_line", 1) <= 1000000
                or type(args.get("limit", 100)) is not int
                or not 1 <= args.get("limit", 100) <= 200
            ):
                raise FileMemError(
                    "read_file requires start_line 1–1000000 and limit 1–200.",
                    "invalid_tool",
                    2,
                )
        if (
            set(args) - fields
            or (
                "source_id" in args
                and (
                    not isinstance(args["source_id"], str)
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args["source_id"])
                )
            )
            or not isinstance(args.get("path", "."), str)
            or not 1 <= len(args.get("path", ".")) <= 1000
            or any(c in args.get("path", ".") for c in ("\x00", "\\"))
            or args.get("path", ".").startswith(("/", "~"))
            or (
                call.name == "grep"
                and (
                    not isinstance(args.get("pattern"), str)
                    or not 1 <= len(args.get("pattern", "")) <= 500
                    or "\n" in args["pattern"]
                    or "\r" in args["pattern"]
                    or "\x00" in args["pattern"]
                    or type(args.get("ignore_case", False)) is not bool
                    or type(args.get("recursive", True)) is not bool
                    or type(args.get("limit", 20)) is not int
                    or not 1 <= args.get("limit", 20) <= 20
                )
            )
        ):
            raise FileMemError(
                "Use a source ID and relative path; grep requires a literal pattern and boolean options.",
                "invalid_tool",
                2,
            )
        args.setdefault("path", ".")
    elif call.name in {"escalate", "parse_document", "transcribe_audio"}:
        if (
            set(args) != {"source_id", "path"}
            or not isinstance(args["source_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args["source_id"])
            or not isinstance(args["path"], str)
            or not 1 <= len(args["path"]) <= 1000
            or any(c in args["path"] for c in ("\x00", "\\"))
            or args["path"].startswith(("/", "~"))
            or ".." in args["path"].split("/")
        ):
            raise FileMemError(
                "escalate requires a source_id and one source-relative file path.",
                "invalid_tool",
                2,
            )
    elif call.name == "inspect_image":
        if (
            set(args) - {"source_id", "path", "question", "page", "attachment", "region", "regions"}
            or not {"source_id", "path"} <= set(args)
            or (
                "page" in args
                and (type(args["page"]) is not int or not 1 <= args["page"] <= 1000)
            )
            or not isinstance(args["source_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args["source_id"])
            or not isinstance(args["path"], str)
            or not 1 <= len(args["path"]) <= 1000
            or any(c in args["path"] for c in ("\x00", "\\"))
            or args["path"].startswith(("/", "~"))
            or ".." in args["path"].split("/")
            or (
                "question" in args
                and (
                    not isinstance(args["question"], str)
                    or not 1 <= len(args["question"]) <= 2000
                    or "\x00" in args["question"]
                )
            )
            or (
                "attachment" in args
                and (
                    not isinstance(args["attachment"], str)
                    or not 6 <= len(args["attachment"]) <= 200
                    or not re.fullmatch(r"mime:(?:\d+)(?:\.\d+)*", args["attachment"])
                )
            )
            or (
                "region" in args
                and (
                    not isinstance(args["region"], list)
                    or len(args["region"]) != 4
                    or any(type(item) not in (int, float) or not 0 <= item <= 1 for item in args["region"])
                    or args["region"][0] > args["region"][2]
                    or args["region"][1] > args["region"][3]
                    or args["region"][0] == args["region"][2]
                    or args["region"][1] == args["region"][3]
                )
            )
            or ("region" in args and "regions" in args)
            or (
                "regions" in args
                and (
                    not isinstance(args["regions"], list)
                    or not 1 <= len(args["regions"]) <= 4
                    or any(
                        not isinstance(box, list)
                        or len(box) != 4
                        or any(type(item) not in (int, float) or not 0 <= item <= 1 for item in box)
                        or box[0] > box[2]
                        or box[1] > box[3]
                        or box[0] == box[2]
                        or box[1] == box[3]
                        for box in args["regions"]
                    )
                )
            )
        ):
            raise FileMemError(
                "inspect_image requires a source_id and one source-relative image or PDF path, page 1–1000 for PDFs, and an optional question.",
                "invalid_tool",
                2,
            )
    elif call.name == "scan_video_keyframes":
        allowed = {"source_id", "path", "limit"}
        limit = args.get("limit", 8)
        if (
            set(args) - allowed
            or set(args) < {"source_id", "path"}
            or not isinstance(args["source_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args["source_id"])
            or not isinstance(args["path"], str)
            or not 1 <= len(args["path"]) <= 1000
            or any(c in args["path"] for c in ("\x00", "\\"))
            or args["path"].startswith(("/", "~"))
            or ".." in args["path"].split("/")
            or type(limit) is not int
            or not 1 <= limit <= 32
        ):
            raise FileMemError(
                "scan_video_keyframes requires a source_id, one source-relative video path and limit 1-32.",
                "invalid_tool",
                2,
            )
    elif call.name == "inspect_video":
        allowed = {"source_id", "path", "question", "times", "start", "end", "fps", "count"}
        times = args.get("times")
        start = args.get("start")
        end = args.get("end")
        fps = args.get("fps")
        count = args.get("count")
        if (
            set(args) - allowed
            or set(args) < {"source_id", "path"}
            or not isinstance(args["source_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args["source_id"])
            or not isinstance(args["path"], str)
            or not 1 <= len(args["path"]) <= 1000
            or any(c in args["path"] for c in ("\x00", "\\"))
            or args["path"].startswith(("/", "~"))
            or ".." in args["path"].split("/")
            or (
                "question" in args
                and (
                    not isinstance(args["question"], str)
                    or not 1 <= len(args["question"]) <= 2000
                    or "\x00" in args["question"]
                )
            )
            or (
                times is not None
                and (
                    not isinstance(times, list)
                    or not 1 <= len(times) <= 8
                    or len({round(float(value), 3) for value in times if isinstance(value, (int, float)) and not isinstance(value, bool)}) != len(times)
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or value != value
                        or value < 0
                        for value in times
                    )
                )
            )
            or (
                start is not None
                and (
                    isinstance(start, bool) or not isinstance(start, (int, float)) or start < 0
                )
            )
            or (
                end is not None
                and (
                    isinstance(end, bool) or not isinstance(end, (int, float)) or end < 0
                )
            )
            or (end is not None and start is None)
            or (
                fps is not None
                and (
                    isinstance(fps, bool)
                    or not isinstance(fps, (int, float))
                    or fps <= 0
                    or times is not None
                )
            )
            or (
                count is not None
                and (isinstance(count, bool) or type(count) is not int or not 1 <= count <= 8)
            )
        ):
            raise FileMemError(
                "inspect_video requires a source_id and one source-relative video path, "
                "with optional question, times or start/end range plus fps or count 1-8.",
                "invalid_tool",
                2,
            )
    elif call.name == "plan_escalation":
        query = args.get("query")
        claim = args.get("claim_type")
        source_id = args.get("source_id")
        limit = args.get("limit", 10)
        if (
            set(args) - {"query", "claim_type", "source_id", "limit"}
            or "query" not in args
            or "claim_type" not in args
            or not isinstance(query, str)
            or not query.strip()
            or len(query) > 4000
            or not isinstance(claim, str)
            or not claim.strip()
            or len(claim) > 40
            or (
                source_id is not None
                and (
                    not isinstance(source_id, str)
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", source_id)
                )
            )
            or type(limit) is not int
            or not 1 <= limit <= 50
        ):
            raise FileMemError(
                "plan_escalation requires a query and a claim type from the closed typology, with optional source_id and limit 1-50.",
                "invalid_tool",
                2,
            )
        args["limit"] = limit
    elif call.name == "collect":
        source_id = args.get("source_id")
        level = args.get("level")
        offset = args.get("offset", 0)
        limit = args.get("limit", 50)
        generation = args.get("expect_generation")
        if (
            set(args)
            - {
                "source_id",
                "extension",
                "status",
                "level",
                "event_kind",
                "modified_after",
                "modified_before",
                "text",
                "reduce",
                "offset",
                "limit",
                "expect_generation",
                "persist",
                "set_id",
                "owner_only",
            }
            or (
                source_id is not None
                and (
                    not isinstance(source_id, str)
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", source_id)
                )
            )
            or any(
                args.get(name) is not None
                and (
                    not isinstance(args.get(name), str)
                    or not args.get(name)
                    or len(args.get(name)) > 40
                )
                for name in ("extension", "status", "event_kind")
            )
            or (level is not None and (type(level) is not int or not 0 <= level <= 9))
            or type(offset) is not int
            or not 0 <= offset <= 10000
            or type(limit) is not int
            or not 1 <= limit <= 200
            or (
                generation is not None
                and (type(generation) is not int or generation < 0)
            )
            or any(
                args.get(name) is not None
                and (
                    not isinstance(args.get(name), str)
                    or len(args.get(name)) > 40
                    or "\x00" in args.get(name)
                    or "\n" in args.get(name)
                )
                for name in ("modified_after", "modified_before")
            )
            or (
                args.get("text") is not None
                and (
                    not isinstance(args.get("text"), str)
                    or not args.get("text").strip()
                    or len(args.get("text")) > 200
                    or "\x00" in args.get("text")
                    or "\n" in args.get("text")
                    or "\r" in args.get("text")
                )
            )
            or (
                args.get("text") is not None
                and args.get("event_kind") is not None
            )
            or args.get("reduce") not in (None, "sum", "mean", "min", "max")
            or (
                args.get("reduce") is not None
                and args.get("event_kind") is not None
            )
            or (
                args.get("persist") is not None
                and type(args.get("persist")) is not bool
            )
            or (
                args.get("owner_only") is not None
                and type(args.get("owner_only")) is not bool
            )
            or (
                args.get("set_id") is not None
                and (
                    not isinstance(args.get("set_id"), str)
                    or not args.get("set_id")
                    or len(args.get("set_id")) > 128
                    or not re.fullmatch(r"[0-9a-f]+", args.get("set_id"))
                )
            )
        ):
            raise FileMemError(
                "collect takes optional metadata filters, text, reduce sum/mean/min/max, offset 0-10000 and limit 1-200.",
                "invalid_tool",
                2,
            )
        args["offset"] = offset
        args["limit"] = limit
    elif call.name == "map_extract":
        fields = args.get("fields")
        where = args.get("where")
        if (
            set(args) - {"set_id", "fields", "limit", "reduce", "labels", "where"}
            or not isinstance(args.get("set_id"), str)
            or not re.fullmatch(r"[0-9a-f]+", args.get("set_id", ""))
            or not isinstance(fields, list)
            or not 1 <= len(fields) <= 16
            or len(set(fields)) != len(fields)
            or any(
                field not in SET_PROJECTION_FIELDS
                for field in fields
            )
            or type(args.get("limit", 200)) is not int
            or not 1 <= args.get("limit", 200) <= 200
            or args.get("reduce") not in (None, "count", "sum", "mean", "min", "max")
            or (
                args.get("reduce") is not None
                and args.get("reduce") != "count"
                and (("numeric_values" in fields) == ("label_values" in fields))
            )
            or (
                args.get("reduce") is not None
                and args.get("reduce") != "count"
                and "label_values" in fields
                and (
                    not isinstance(args.get("labels"), list)
                    or len(args.get("labels")) != 1
                )
            )
            or (
                args.get("labels") is not None
                and (
                    not isinstance(args.get("labels"), list)
                    or not 1 <= len(args.get("labels")) <= 16
                    or len(set(args.get("labels"))) != len(args.get("labels"))
                    or any(not isinstance(label, str) or not label.strip() or len(label) > 80 for label in args.get("labels"))
                )
            )
            or ("label_values" in fields and not args.get("labels"))
            or (
                where is not None
                and (
                    not isinstance(where, list)
                    or not 1 <= len(where) <= 8
                    or any(
                        not isinstance(item, dict)
                        or set(item) != {"field", "label", "operator", "value"}
                        or item.get("field") != "label_values"
                        or item.get("operator") not in {
                            "equals", "contains", "date_after", "date_on_or_after",
                            "date_before", "date_on_or_before",
                        }
                        or not isinstance(item.get("label"), str)
                        or not item["label"].strip()
                        or not isinstance(item.get("value"), str)
                        or not item["value"].strip()
                        or len(item["value"]) > 120
                        for item in where
                    )
                    or "label_values" not in fields
                    or not args.get("labels")
                    or any(item["label"] not in args["labels"] for item in where)
                )
            )
        ):
            raise FileMemError(
                "map_extract requires a persisted set_id, 1–16 unique closed fields and limit 1–200; label_values requires labels.",
                "invalid_tool",
                2,
            )
        args["limit"] = args.get("limit", 200)
    elif call.name == "profile_events":
        source_id = args.get("source_id")
        limit = args.get("limit", 100)
        if (
            set(args) - {"source_id", "start", "end", "group_by", "event_kind", "owner_only", "limit"}
            or (source_id is not None and (not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", source_id)))
            or any(
                args.get(name) is not None
                and (not isinstance(args.get(name), str) or not args.get(name) or len(args.get(name)) > 40 or "\x00" in args.get(name))
                for name in ("start", "end")
            )
            or (
                args.get("event_kind") is not None
                and (
                    not isinstance(args.get("event_kind"), str)
                    or not args.get("event_kind")
                    or len(args.get("event_kind")) > 40
                )
            )
            or args.get("group_by", "weekday") not in {"weekday", "hour", "kind", "path", "place"}
            or (args.get("owner_only") is not None and type(args.get("owner_only")) is not bool)
            or type(limit) is not int
            or not 1 <= limit <= 200
        ):
            raise FileMemError(
                "profile_events takes optional ISO bounds, group_by weekday/hour/kind/path/place, owner_only and limit 1-200.",
                "invalid_tool",
                2,
            )
        args["limit"] = limit
    elif call.name == "verify_event_pattern":
        source_id = args.get("source_id")
        group = args.get("group")
        min_support = args.get("min_support", 2)
        min_contrast = args.get("min_contrast", 1.5)
        if (
            set(args) - {
                "source_id", "start", "end", "group_by", "group", "event_kind",
                "owner_only", "min_support", "min_contrast",
            }
            or not isinstance(group, str) or not group or len(group) > 200
            or (source_id is not None and (not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", source_id)))
            or any(
                args.get(name) is not None
                and (not isinstance(args.get(name), str) or not args.get(name) or len(args.get(name)) > 40 or "\x00" in args.get(name))
                for name in ("start", "end")
            )
                or args.get("group_by", "weekday") not in {"weekday", "hour", "kind", "path", "place"}
            or (
                args.get("event_kind") is not None
                and (not isinstance(args.get("event_kind"), str) or not args.get("event_kind") or len(args.get("event_kind")) > 40)
            )
            or (args.get("owner_only") is not None and type(args.get("owner_only")) is not bool)
            or type(min_support) is not int or not 1 <= min_support <= 10000
            or isinstance(min_contrast, bool) or not isinstance(min_contrast, (int, float)) or not 0 < min_contrast <= 100
        ):
            raise FileMemError(
                "verify_event_pattern requires group, closed grouping, optional bounds and positive thresholds.",
                "invalid_tool",
                2,
            )
    elif call.name == "update_plan":
        obligations = args.get("obligations")
        routes = {"name", "literal", "topic", "set", "content", "perception"}
        statuses = {"open", "satisfied", "conflicting", "unresolved"}
        fields = {"id", "claim", "claim_type", "route", "scope", "status",
                  "set_id", "support_labels", "counterevidence_labels", "gaps", "support_quote",
                  "evidence_scope", "requirement_ids", "weight"}
        bounded = {"id": 8, "claim": 200, "claim_type": 40, "scope": 200,
                   "set_id": 128}

        def _item_error(item):
            if not isinstance(item, dict):
                return "each obligation must be a JSON object"
            extra = set(item) - fields
            if extra:
                return "unsupported obligation field(s): " + ", ".join(sorted(extra))
            if "id" not in item and ("route" not in item or "claim" not in item):
                return "a new obligation needs both claim and route; updates need an existing id"
            if "id" not in item and "claim_type" not in item:
                return "a new obligation requires claim_type; existence is not a content default"
            from filemem.claims.types import importance, scope_fields
            try:
                importance(item.get("weight", 1.0))
                scope_fields(item.get("evidence_scope"))
            except ValueError as exc:
                return str(exc)
            if "evidence_scope" in item and item["evidence_scope"] is None:
                return "evidence_scope must be an object; unknown dimensions may be null"
            if "requirement_ids" in item:
                ids = item["requirement_ids"]
                if (not isinstance(ids, list) or len(ids) > 12
                        or any(not isinstance(i, str) or not re.fullmatch(r"q[1-9][0-9]?", i) for i in ids)
                        or len(set(ids)) != len(ids)):
                    return "requirement_ids must be a unique bounded list of question IDs"
            if "route" in item and (
                not isinstance(item["route"], str) or item["route"] not in routes
            ):
                return "route must be one of: " + ", ".join(sorted(routes))
            if "status" in item and (
                not isinstance(item["status"], str) or item["status"] not in statuses
            ):
                return "status must be one of: " + ", ".join(sorted(statuses))
            for key, limit in bounded.items():
                value = item.get(key)
                if key not in item:
                    continue
                if not isinstance(value, str) or not value.strip():
                    return f"{key} must be a non-empty string"
                if len(value) > limit:
                    return f"{key} exceeds the {limit}-character limit; shorten it"
                if any(ord(character) < 32 for character in value):
                    return f"{key} contains a control character"
            for key in ("support_labels", "counterevidence_labels"):
                if key in item:
                    labels = item[key]
                    if (not isinstance(labels, list) or len(labels) > 12
                        or any(type(label) is not int or label < 1 for label in labels)
                        or len(set(labels)) != len(labels)):
                        return f"{key} must be a unique JSON list of at most 12 positive integer labels"
            if "support_quote" in item and (not isinstance(item["support_quote"], str)
                    or not item["support_quote"].strip() or len(item["support_quote"]) > 1000):
                return "support_quote must be a non-empty string of at most 1000 characters"
            if "gaps" in item:
                gaps = item["gaps"]
                if (not isinstance(gaps, list) or len(gaps) > 12
                    or any(not isinstance(gap, str) or not gap.strip() or len(gap) > 200
                           or any(ord(c) < 32 for c in gap) for gap in gaps)):
                    return "gaps must be a JSON list of at most 12 non-empty strings (200 characters each)"
            return None

        item_errors = [error for item in obligations or [] if (error := _item_error(item))]

        if (
            set(args) != {"obligations"}
            or not isinstance(obligations, list)
            or not 1 <= len(obligations) <= 12
            or bool(item_errors)
        ):
            detail = (
                item_errors[0] if item_errors else
                "obligations must be a list containing 1–12 items"
            )
            raise FileMemError(
                "update_plan rejected the request: " + detail + ". Use only documented fields; `gaps`, `support_labels` and `counterevidence_labels` must be bounded JSON lists.",
                "invalid_tool",
                2,
            )
    elif call.name in {"video_frontier", "watch_video", "search_video_memory", "revisit_video"}:
        required = {"source_id", "path"}
        allowed = {"source_id", "path"}
        if call.name == "video_frontier":
            allowed |= {"limit", "window"}
        elif call.name == "watch_video":
            allowed |= {"start", "end", "fps", "count"}
        elif call.name == "search_video_memory":
            allowed |= {"query", "limit", "cursor"}
            required |= {"query"}
        else:
            allowed |= {"node_id", "question", "fps", "count"}
            required |= {"node_id", "question"}
        if (
            set(args) - allowed or not required <= set(args)
            or not isinstance(args.get("source_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args["source_id"])
            or not isinstance(args.get("path"), str)
            or not 1 <= len(args["path"]) <= 1000
            or any(c in args["path"] for c in ("\x00", "\\"))
            or args["path"].startswith(("/", "~"))
            or ".." in args["path"].split("/")
            or ("query" in args and (not isinstance(args["query"], str) or not args["query"].strip() or len(args["query"]) > 4000))
            or ("question" in args and (not isinstance(args["question"], str) or not args["question"].strip() or len(args["question"]) > 2000))
            or any(args.get(key) is not None and (isinstance(args[key], bool) or not isinstance(args[key], (int, float)) or args[key] <= 0) for key in ("fps",))
            or ("count" in args and (type(args["count"]) is not int or not 1 <= args["count"] <= 8))
            or (call.name == "video_frontier" and (type(args.get("limit", 8)) is not int or not 1 <= args.get("limit", 8) <= 32))
            or (call.name == "video_frontier" and (isinstance(args.get("window", 30.0), bool) or not isinstance(args.get("window", 30.0), (int, float)) or args.get("window", 30.0) != args.get("window", 30.0) or not 0 < args.get("window", 30.0) <= 600))
            or (call.name == "search_video_memory" and (type(args.get("limit", 8)) is not int or not 1 <= args.get("limit", 8) <= 20))
            or (call.name == "search_video_memory" and "cursor" in args and (
                not isinstance(args["cursor"], str) or len(args["cursor"]) > 320
                or re.fullmatch(VIDEO_MEMORY_CURSOR_PATTERN, args["cursor"]) is None))
        ):
            raise FileMemError("Invalid bounded video-memory arguments.", "invalid_tool", 2)
    elif call.name == "read_evidence":
        if (
            set(args) != {"evidence_id"}
            or not isinstance(args["evidence_id"], str)
            or not re.fullmatch(r"[a-f0-9]{64}", args["evidence_id"])
        ):
            raise FileMemError(
                "read_evidence requires an evidence ID returned by search, grep, ls or read_file.",
                "invalid_tool",
                2,
            )
    elif call.name in {"search", "lookup_memory"}:
        query, limit = args.get("query"), args.get("limit", 5)
        if (
            set(args) - {"query", "limit"}
            or not isinstance(query, str)
            or not query.strip()
            or len(query) > 4000
            or type(limit) is not int
            or not 1 <= limit <= 10
        ):
            raise FileMemError(
                "Use a query of 1–4000 characters and limit 1–10.", "invalid_tool", 2
            )
        args["limit"] = limit
    elif call.name == "search_catalog":
        query, limit, source_id = args.get("query"), args.get("limit", 20), args.get("source_id")
        offset = args.get("offset", 0)
        if (
            set(args) - {"query", "source_id", "limit", "offset"}
            or not isinstance(query, str) or not query.strip() or len(query) > 200
            or (source_id is not None and (not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", source_id)))
            or type(limit) is not int or not 1 <= limit <= 100
            or type(offset) is not int or not 0 <= offset <= 10000
        ):
            raise FileMemError(
                "search_catalog requires a short metadata query, optional source_id and limit 1-100.",
                "invalid_tool",
                2,
            )
        args["limit"] = limit
        args["offset"] = offset
    else:
        raise FileMemError(
            "Unknown tool. The production facade exposes search, read, parse_document, transcribe_audio, analyze_set, screen_video_candidates, caption_video_sparse, caption_video_dense, and caption_video_query.",
            "invalid_tool",
            2,
        )
    return args
