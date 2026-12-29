"""Human and JSON rendering of command results."""

import json
import typer
from rich.console import Console
from filemem.interfaces.text import safe_text


console = Console()

def emit(ctx, result, as_json=False):
    if as_json or ctx.find_root().obj["json"]:
        typer.echo(json.dumps(result, ensure_ascii=False))
    elif isinstance(result, dict) and "answer" in result:
        console.print(safe_text(result["answer"]), markup=False)
        for citation in result["citations"]:
            location = (citation.get("locator", "metadata") if citation.get("kind") == "metadata"
                        else f"{citation['start_line']}-{citation['end_line']}")
            console.print(
                safe_text(
                    f"[{citation['label']}] {citation['path']}:{location}"
                ),
                markup=False,
                style="dim",
            )
        console.print(result["validation"], markup=False, style="dim")
    elif isinstance(result, dict) and "hits" in result:
        if not result["hits"]:
            console.print(
                "No matching live evidence. Try different words or run filemem index."
            )
        for hit in result["hits"]:
            console.print(
                safe_text(f"{hit['path']}:{hit['start_line']}-{hit['end_line']}"),
                markup=False,
                style="cyan",
            )
            console.print(safe_text(hit["text"]), markup=False)
    elif isinstance(result, dict) and "events" in result:
        if not result["events"]:
            console.print(
                "No timestamped events. Run filemem index after adding files.",
                markup=False,
            )
        for event in result["events"]:
            when = event.get("start") or "unknown time"
            label = f"{when}  {event['kind']}  {event['path']}"
            if event.get("summary"):
                label = f"{label}  {event['summary']}"
            console.print(safe_text(label), markup=False)
        console.print(result["coverage"], markup=False, style="dim")
    elif isinstance(result, dict) and "entities" in result:
        if not result["entities"]:
            console.print(
                "No deterministic entities. Run filemem index after adding files.",
                markup=False,
            )
        for entity in result["entities"]:
            label = f"{entity['value']}  {entity['kind']}  {entity['path']}"
            if entity.get("owner"):
                label = f"{label}  (owner)"
            console.print(safe_text(label), markup=False)
        console.print(result["coverage"], markup=False, style="dim")
    elif isinstance(result, dict) and "groups" in result:
        if not result["groups"]:
            console.print(
                "No groups. Run filemem index after adding files.", markup=False
            )
        for group in result["groups"]:
            label = f"{group['group']}  {group['count']}"
            if "size_bytes" in group:
                label = f"{label}  {group['size_bytes']} bytes"
            console.print(safe_text(label), markup=False)
        console.print(result["coverage"], markup=False, style="dim")
    elif isinstance(result, dict) and "records" in result and "totals" in result:
        if not result["records"]:
            console.print("No recorded usage. Run filemem index first.", markup=False)
        for record in result["records"]:
            label = f"{record['started_at']}  {record['operation']}  {record['duration_ms']} ms"
            if record.get("path"):
                label = f"{label}  {record['path']}"
            if record.get("total_tokens"):
                label = f"{label}  {record['total_tokens']} tokens"
            console.print(safe_text(label), markup=False)
        for operation, total in sorted(result["totals"].items()):
            console.print(
                safe_text(
                    f"{operation}: {total['calls']} calls  {total['duration_ms']} ms  {total['total_tokens']} tokens"
                ),
                markup=False,
                style="dim",
            )
        console.print(result["coverage"], markup=False, style="dim")
    elif isinstance(result, dict) and "candidates" in result and "blocked" in result:
        state = "satisfied" if result["satisfied"] else "unmet"
        console.print(f"claim {result['claim_type']}: {state}", markup=False)
        for entry in result["satisfying"]:
            locator = entry.get("locator") or ""
            console.print(
                safe_text(f"  satisfied by  {entry['path']}  {locator}"),
                markup=False,
            )
        for entry in result["candidates"]:
            grant = "  (grant required)" if entry.get("grant_required") else ""
            console.print(
                safe_text(
                    f"  escalate  {entry['path']}  level {entry['level']}  {entry['action']}{grant}"
                ),
                markup=False,
            )
        for entry in result["blocked"]:
            console.print(
                safe_text(f"  blocked  {entry['path']}  level {entry['level']}"),
                markup=False,
            )
        console.print(result["coverage"], markup=False, style="dim")
    elif isinstance(result, dict) and "members" in result and "exhaustive" in result:
        count = result["count"] if result["exhaustive"] else f"at least {result['at_least']}"
        console.print(
            f"set {result['set_id'][:12]}  generation {result['generation']}  "
            f"members {count}  exhaustive {result['exhaustive']}",
            markup=False,
        )
        if result.get("persisted"):
            console.print("  persisted durably; reuse with --set-id.", markup=False, style="dim")
        if result.get("verified"):
            console.print("  verified against stored set.", markup=False, style="dim")
        if not result["members"]:
            console.print("No matching rows in this scope.", markup=False)
        for member in result["members"]:
            locator = member.get("locator") or ""
            console.print(
                safe_text(
                    f"  {member['path']}  {member['kind']}  {locator}"
                ),
                markup=False,
            )
        if result.get("next_offset") is not None:
            console.print(
                safe_text(f"  next_offset: {result['next_offset']}"),
                markup=False,
                style="dim",
            )
        console.print(result["coverage"], markup=False, style="dim")
    elif isinstance(result, dict) and result.get("observation_kind") == "vlm_description":
        console.print(
            safe_text(f"{result['path']}  {result['media_type']}  {result['width']}x{result['height']}"),
            markup=False,
        )
        console.print(result["observation"], markup=False)
        console.print(
            safe_text(f"model: {result['model']}  locator: {result['locator']}"),
            markup=False,
            style="dim",
        )
        console.print(result["coverage"], markup=False, style="dim")
    else:
        console.print(
            safe_text(json.dumps(result, ensure_ascii=False, indent=2)), markup=False
        )
