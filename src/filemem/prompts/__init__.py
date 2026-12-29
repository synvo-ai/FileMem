"""Validated packaged instructions; never load prompts from source documents."""

import hashlib
import json
import re
from importlib.resources import files

from filemem.errors import FileMemError

AGENT_SECTIONS = (
    ("agent_results", frozenset({"read_result"})),
    ("agent_retrieval", frozenset({"find", "search", "grep", "search_catalog", "read_file",
                                  "read_document", "read_documents", "read_native_units",
                                  "lookup_memory", "ls", "cd", "recall_observations"})),
    ("agent_coverage", frozenset({"update_plan", "collect", "map_extract",
                                 "profile_events", "verify_event_pattern"})),
    ("agent_perception", frozenset({"certify", "plan_escalation", "escalate", "inspect_image",
                                   "video_frontier", "watch_video", "search_video_memory",
                                   "revisit_video", "scan_video_keyframes", "inspect_video"})),
)
ASSETS = ("agent", "agent_facade", "grounding", "citation_repair", "no_progress", "finalize", "content_lookup", "fidelity_escalation", "vision", "obligations", "claim_gate", "claim_semantic", "claim_verify", "planning", "working_state", "evidence_draft", "evidence_review", *(name for name, _ in AGENT_SECTIONS))


def _restricted_yaml(raw):
    """Flat metadata plus a final block scalar; intentionally not general YAML.

    No tags, aliases, nesting, includes, interpolation, or third-party loader.
    Restricting the supported syntax makes packaged assets auditable/offline.
    """
    result = {}
    lines = raw.splitlines()
    for index, line in enumerate(lines):
        match = re.fullmatch(r"([a-z_]+): (.+)", line)
        if not match:
            raise ValueError("Unsupported YAML syntax")
        key, value = match.groups()
        if key in result:
            raise ValueError("Duplicate key")
        if key == "content":
            if value not in (">-", "|-", "|"):
                raise ValueError("Content must be the final block scalar")
            body = lines[index + 1 :]
            if not body or any(not item.startswith("  ") for item in body):
                raise ValueError("Content must use two-space indentation")
            result[key] = (" " if value == ">-" else "\n").join(
                item[2:] for item in body
            )
            if value == "|":
                result[key] += "\n"
            return result
        if key in ("schema_version", "variables", "version"):
            if (
                (key == "schema_version" and value != "1")
                or (key == "variables" and value != "[]")
                or (
                    key == "version"
                    and not re.fullmatch(r'"[A-Za-z0-9._-]{1,32}"', value)
                )
            ):
                raise ValueError("Unsupported metadata value")
            result[key] = json.loads(value)
        elif re.fullmatch(r"[A-Za-z0-9 ._-]+", value):
            result[key] = value
        else:
            raise ValueError("Unsupported metadata scalar")
    raise ValueError("Missing content")


# Packaged assets are grouped by the stage that sends them; ids and names are
# independent of the folder.
FOLDERS = {
    "agent": ("agent", "agent_core", "agent_batch", "agent_facade", "agent_results",
              "agent_retrieval", "agent_coverage", "agent_perception"),
    "turn": ("content_lookup", "finalize", "grounding", "no_progress", "obligations",
             "planning", "working_state", "citation_repair"),
    "claims": ("claim_gate", "claim_semantic", "claim_verify", "evidence_draft", "evidence_review"),
    "perception": ("vision", "fidelity_escalation"),
    "eval": ("eval_judge",),
}
FOLDER_OF = {name: folder for folder, names in FOLDERS.items() for name in names}


def read_asset(name):
    """Return the raw packaged YAML for one prompt name."""
    if name not in FOLDER_OF:
        raise FileMemError("Unknown packaged prompt.", "prompt_error", 1)
    return files(__package__).joinpath(FOLDER_OF[name], name + ".yaml").read_text(encoding="utf-8")


def parse_asset(raw, name):
    try:
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > 32768:
            raise ValueError("Prompt too large")
        asset = _restricted_yaml(raw)
        if not isinstance(asset, dict) or set(asset) != {
            "schema_version",
            "id",
            "version",
            "description",
            "role",
            "variables",
            "content",
        }:
            raise ValueError("Invalid prompt fields")
        if (
            type(asset["schema_version"]) is not int
            or asset["schema_version"] != 1
            or asset["id"] != "filemem." + name
            or asset["role"] not in ("system", "user")
            or asset["variables"] != []
        ):
            raise ValueError("Unsupported prompt schema")
        for key in ("id", "version", "description", "content"):
            if not isinstance(asset[key], str) or not asset[key].strip():
                raise ValueError("Empty prompt metadata/content")
        return asset
    except (ValueError, TypeError) as exc:
        raise FileMemError(
            "Packaged prompt failed validation.", "prompt_error", 1
        ) from exc


def load(name):
    if name not in ASSETS:
        raise FileMemError("Unknown packaged prompt.", "prompt_error", 1)
    raw = read_asset(name)
    return parse_asset(raw, name)


def content(name):
    return load(name)["content"]


def strict_claim_content(mode, settings=None):
    """Choose one packaged contract; never mix literal and semantic instructions."""
    text = content("claim_semantic" if mode in {"semantic_once", "semantic_adaptive"} else "claim_gate")
    if mode == "semantic_adaptive":
        from filemem.claims.review import semantic_review_limits
        total, per_call = semantic_review_limits(settings or {})
        text = text.replace("STRICT_VERIFIER=semantic_once", "STRICT_VERIFIER=semantic_adaptive")
        text = text.replace("At most one such support call is available per run after deterministic checks;",
            f"At most three conditional support calls share {total} seconds per run, with at most {per_call} seconds per call, within the parent question budget after deterministic checks; only changed unresolved claims or changed bound source observations qualify, and failed calls are never retried;")
    return text


def core_content(profile="core"):
    """Load the compact production core, kept separate from legacy guidance."""
    raw = read_asset("agent_core")
    asset = parse_asset(raw, "agent_core")
    if asset["role"] != "system":
        raise FileMemError("Agent core must be a system asset.", "prompt_error", 1)
    if profile == "core":
        return asset["content"]
    if profile != "batch":
        raise FileMemError("Unknown agent prompt profile.", "prompt_error", 1)
    extra = parse_asset(
        read_asset("agent_batch"),
        "agent_batch",
    )
    if extra["role"] != "system":
        raise FileMemError("Agent batch guidance must be a system asset.", "prompt_error", 1)
    return asset["content"] + "\n\n" + extra["content"]


def agent_profile_manifest(profile):
    if profile == "batch":
        extra = parse_asset(
            read_asset("agent_batch"),
            "agent_batch",
        )
        return [{"id": "filemem.agent_profile", "version": "batch." + extra["version"],
                 "sha256": hashlib.sha256(core_content("batch").encode()).hexdigest()}]
    if profile == "core":
        asset = parse_asset(
            read_asset("agent_core"),
            "agent_core",
        )
    elif profile == "legacy":
        asset = load("agent_facade")
    else:
        raise FileMemError("Unknown agent prompt profile.", "prompt_error", 1)
    digest = hashlib.sha256(asset["content"].encode()).hexdigest()
    return [{
        "id": "filemem.agent_profile",
        "version": f"{profile}.{asset['version']}",
        "sha256": digest,
    }]


def _system_content(name):
    asset = load(name)
    if asset["role"] != "system":
        raise FileMemError("Agent section must be a system asset.", "prompt_error", 1)
    return asset["content"]


def agent_instructions(tool_names):
    """Compose trusted packaged sections for the fixed production tool catalog.

    No query, file text, arbitrary asset names or tool descriptions are accepted.
    Removing a required tool requires deliberately updating its guidance too.
    """
    names = tuple(tool_names)
    if (not 1 <= len(names) <= 64
            or any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name)
                   for name in names)
            or len(set(names)) != len(names)):
        raise FileMemError("Invalid agent tool catalog.", "prompt_error", 1)
    available = set(names)
    sections = ["## Core\n" + _system_content("agent"),
                "## Available tools\n" + ", ".join(names)
                + ". Use the supplied schemas for arguments and limits."]
    for name, required in AGENT_SECTIONS:
        if not required <= available:
            raise FileMemError("Agent guidance does not match its tool catalog.", "prompt_error", 1)
        sections.append("## " + name.removeprefix("agent_").capitalize() + "\n" + _system_content(name))
    rendered = "\n\n".join(sections)
    # A finite bound on the combined packaged assets.
    if len(rendered.encode("utf-8")) > 32768:
        raise FileMemError("Composed agent prompt exceeds its byte bound.", "prompt_error", 1)
    return rendered


def manifest():
    return [
        {
            "id": asset["id"],
            "version": asset["version"],
            "sha256": hashlib.sha256(asset["content"].encode()).hexdigest(),
        }
        for asset in (load(name) for name in ASSETS)
    ]
