"""Model-facing feedback built from tool results: summaries, source-span
tracking and repair prompts.  No storage or permission access."""

import hashlib
import json
import re
from filemem.claims.types import CLAIM_TYPES


# Recognized tool names. Unknown names never surface their arguments; they are
# reported only as an opaque "invalid tool request".
TOOL_NAMES = frozenset(
    {
        "search",
        "search_catalog",
        "read_evidence",
        "read_native_units",
        "read_file",
        "read_document",
        "read_documents",
        "read_result",
        "lookup_memory",
        "ls",
        "cd",
        "grep",
        "find",
        "escalate",
        "inspect_image",
        "scan_video_keyframes",
        "inspect_video",
        "video_frontier",
        "watch_video",
        "search_video_memory",
        "revisit_video",
        "plan_escalation",
        "collect",
        "map_extract",
        "profile_events",
        "verify_event_pattern",
        "update_plan",
        "recall_observations",
        "certify",
        "read",
        "parse_document",
        "transcribe_audio",
        "analyze_set",
        "caption_video_sparse",
        "caption_video_dense",
        "caption_video_query",
        "load_skill",
    }
)
INVESTIGATION_TOOL_NAMES = TOOL_NAMES - {
    "cd", "plan_escalation", "video_frontier", "update_plan", "certify", "load_skill",
}
SOURCE_READ_TOOLS = frozenset({
    "read", "read_document", "read_documents", "read_file", "read_evidence", "grep",
})
MAX_TRACKED_SOURCE_SPANS = 256
MAX_SOURCE_SPAN_DELIVERIES = 4


def source_span_signatures(tool_name, observation):
    """Hash delivered source spans for loop detection without retaining text."""
    if tool_name not in SOURCE_READ_TOOLS or not isinstance(observation, dict):
        return set()
    signatures = set()

    def visit(value):
        if isinstance(value, dict):
            evidence_id = value.get("evidence_id")
            if isinstance(evidence_id, str):
                excerpt = value.get("match_excerpt") if tool_name == "grep" else None
                text = excerpt if isinstance(excerpt, str) and excerpt else value.get("text")
                if isinstance(text, str) and text:
                    material = evidence_id + "\0" + ("excerpt" if excerpt else "text") + "\0" + text
                    signatures.add(hashlib.sha256(material.encode("utf-8")).hexdigest())
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(observation)
    return signatures


def restore_source_span_counts(value):
    """Load the bounded, content-free loop ledger from a checkpoint."""
    if not isinstance(value, dict):
        return {}
    restored = {}
    for key, count in value.items():
        if (isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key)
                and type(count) is int and 1 <= count <= MAX_SOURCE_SPAN_DELIVERIES):
            restored[key] = count
    return dict(list(restored.items())[-MAX_TRACKED_SOURCE_SPANS:])


def bounded(value, limit=60):
    text = value if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""
    text = str(text).replace("\n", " ").replace("\r", " ")
    return text[:limit]


def opened_source_keys(services):
    """Return the run's opened source/document pairs, or None for old adapters."""
    task_state = getattr(services, "task_state", None)
    if not isinstance(task_state, dict):
        return None
    opened = set()
    for encoded in task_state.get("opened_documents") or task_state.get("read_documents", []):
        try:
            key = json.loads(encoded)
        except (TypeError, json.JSONDecodeError):
            continue
        if (isinstance(key, list) and len(key) == 2
                and all(isinstance(part, str) for part in key)):
            opened.add(tuple(key))
    return opened


def opened_citation_rows(services):
    """Describe current labels backed by an opened source or observation."""
    opened = opened_source_keys(services)
    observations = getattr(services, "observation_evidence", set())
    rows = []
    for item in getattr(services, "evidence", {}).values():
        label = getattr(services, "labels", {}).get(getattr(item, "id", None))
        if label is None:
            continue
        observation = getattr(item, "id", None) in observations
        is_opened = (
            opened is None
            or observation
            or (getattr(item, "source_id", None), getattr(item, "document_id", None)) in opened
        )
        is_citable = observation or (
            getattr(item, "start_line", 0) >= 1
            and getattr(item, "end_line", 0) >= getattr(item, "start_line", 0)
        )
        path = getattr(services, "_relative", None)
        try:
            path = path(item) if callable(path) else getattr(item, "path", "")
        except Exception:
            path = getattr(item, "path", "")
        rows.append((label, str(path), is_opened, is_citable))
    return rows


def citation_repair_evidence_context(
    services, answer, *, additional_labels=(), max_chars=4000,
):
    """Repeat failed-draft citations and validator-matched open evidence, bounded.

    The original tool observations remain in history and can be reopened. A
    correction should not duplicate every retrieved passage into the prompt;
    doing so can make an otherwise small citation repair exceed the request
    context guard on long multi-file runs. Additional labels come only from an
    application validator that confirms their source is already open.
    """
    labels = getattr(services, "labels", {})
    evidence = getattr(services, "evidence", {})
    opened = opened_source_keys(services)
    observations = getattr(services, "observation_evidence", set())
    cited = {
        int(label.strip())
        for group in re.findall(r"(?<![\w\\])\[(\d+(?:\s*,\s*\d+)*)\]", answer)
        for label in group.split(",")
        if len(label.strip()) <= 9
    }
    for label in additional_labels:
        if type(label) is int and label > 0:
            cited.add(label)
    rows = []
    for item in evidence.values():
        label = labels.get(item.id)
        if label not in cited or not hasattr(item, "text"):
            continue
        if (
            item.id not in observations
            and not (
                getattr(item, "start_line", 0) >= 1
                and getattr(item, "end_line", 0) >= getattr(item, "start_line", 0)
            )
        ):
            continue
        if (
            opened is not None
            and item.id not in observations
            and (getattr(item, "source_id", None), getattr(item, "document_id", None)) not in opened
        ):
            continue
        path = getattr(item, "path", "")
        relative = getattr(services, "_relative", None)
        if callable(relative):
            try:
                path = relative(item)
            except Exception:
                pass
        rows.append((label, str(path)[:160], str(item.text).replace("\n", " ")[:320]))
    if not rows:
        # If the draft has no usable citations, provide a small recent sample
        # as a navigation aid rather than copying the full evidence ledger.
        for item in list(evidence.values())[-3:]:
            label = labels.get(getattr(item, "id", None))
            if label is not None and hasattr(item, "text"):
                if (
                    item.id not in observations
                    and not (
                        getattr(item, "start_line", 0) >= 1
                        and getattr(item, "end_line", 0) >= getattr(item, "start_line", 0)
                    )
                ):
                    continue
                if (
                    opened is not None
                    and item.id not in observations
                    and (getattr(item, "source_id", None), getattr(item, "document_id", None)) not in opened
                ):
                    continue
                rows.append((label, str(getattr(item, "path", ""))[:160],
                             str(item.text).replace("\n", " ")[:320]))
    parts = []
    remaining = max_chars
    for label, path, excerpt in rows:
        part = f"[{label}] {path}: {excerpt}"
        if len(part) > remaining:
            part = part[:remaining]
        if not part:
            break
        parts.append(part)
        remaining -= len(part) + 2
        if remaining <= 0:
            break
    return "; ".join(parts)


def tool_summary(name, arguments):
    """A short, bounded one-line summary of a recognized tool request.

    Only validated-shape arguments for known tool names are echoed, and every
    field is length-bounded and newline-free. This is presentation metadata for
    the activity view, never a citation, and unknown names stay opaque.
    """
    if name not in TOOL_NAMES:
        return "Invalid tool request"
    try:
        args = json.loads(arguments)
        if not isinstance(args, dict):
            args = {}
    except (ValueError, RecursionError):
        args = {}
    path = bounded(args.get("path", "."))
    if name == "read_documents":
        paths = args.get("paths")
        count = len(paths) if isinstance(paths, list) else 0
        return f"Read documents ({count})"
    if name in {"read_file", "read_document", "read_native_units"}:
        detail = ", ".join(
            f"{key}={args[key]}"
            for key in ("start_line", "limit")
            if isinstance(args.get(key), int) and not isinstance(args.get(key), bool)
        )
        return f"Read {path}" + (f" [{detail}]" if detail else "")
    if name == "search":
        return f'Search "{bounded(args.get("query", ""))}"'
    if name == "grep":
        return f'Grep "{bounded(args.get("pattern", ""))}"'
    if name == "find":
        return f"Find {bounded(args.get('glob') or path)}"
    if name == "ls":
        return f"List {path}"
    if name == "cd":
        return f"cd {path}"
    if name == "read_result":
        return f"Read result {bounded(args.get('result_ref', ''))}"
    if name == "read_evidence":
        return f"Read evidence {bounded(args.get('evidence_id', ''))}"
    if name == "lookup_memory":
        return "Lookup memory"
    if name == "escalate":
        return f"Escalate {path}"
    if name == "inspect_image":
        return f"Inspect image {path}"
    if name == "inspect_video":
        return f"Inspect video {path}"
    if name == "scan_video_keyframes":
        return f"Scan video keyframes {path}"
    if name == "video_frontier":
        return f"Plan video frontier {path}"
    if name == "watch_video":
        return f"Watch video {path}"
    if name == "search_video_memory":
        return "Search video memory"
    if name == "revisit_video":
        return f"Revisit video {path}"
    if name == "plan_escalation":
        return f"Plan {bounded(args.get('claim_type', ''))}"
    if name == "collect":
        fields = [
            f"{key}={bounded(args[key], 30)}"
            for key in ("text", "extension", "status", "event_kind")
            if args.get(key)
        ]
        return "Collect " + (", ".join(fields) if fields else "all")
    if name == "update_plan":
        items = args.get("obligations")
        return f"Plan ({len(items) if isinstance(items, list) else 0})"
    return name


def task_plan_repair_prompt(services, error):
    """Ask for bounded follow-up without naming tools absent from the surface."""
    tools = getattr(services, "model_tools", ())
    names = {
        item.get("function", {}).get("name")
        for item in tools if isinstance(item, dict)
    }
    if "update_plan" in names:
        return (
            services.obligations_prompt
            + " Create the bounded plan before answering. For every new obligation, "
            + "include claim and route and omit id because the application assigns it. "
            + "When revising, copy an exact ID from the most recent returned plan. "
            + "For set/aggregate obligations, bind set_id exactly as returned by analyze_set. "
            + "Use claim_type only from: " + ", ".join(CLAIM_TYPES) + ". "
            + str(error)
        )
    exposed = ", ".join(sorted(name for name in names if isinstance(name, str)))
    return (
        "The application requires a bounded coverage plan for this answer. In ordinary "
        "text, identify the candidate set, scope, required evidence fidelity, and any "
        "known gap only as a work record, then continue the investigation with the available tools. "
        "If the evidence is already complete, replace the prior draft with a direct answer "
        "to the original question. Never make the plan, tool history, correction, or a "
        "reference to a previous answer the final response. "
        "The planning correction is recorded by the application; do not call a planning "
        "tool. Use only these exposed tools: " + (exposed or "none") + ". Do not claim "
        "complete coverage unless the available evidence receipts establish it. "
        + str(error)
    )


def provider_history_call(call):
    """Keep malformed model arguments out of the next provider request.

    The observed tool call and its execution result remain unchanged locally.
    Some native tool parsers reject a follow-up request that replays invalid
    JSON inside an assistant tool-call message, even when the matching tool
    result correctly reports that the call was rejected.
    """
    wire = call.wire()
    if not isinstance(call.arguments, str):
        error_kind = "malformed_json"
    else:
        try:
            arguments = json.loads(call.arguments)
        except (ValueError, RecursionError):
            error_kind = "malformed_json"
        else:
            if isinstance(arguments, dict):
                return wire, None
            error_kind = "non_object"
    wire["function"]["arguments"] = "{}"
    return wire, error_kind
