"""Plain-language chat messages for command results."""

import json
import os
import time


def short(path) -> str:
    """Show a path with ~ for the home directory."""
    path = str(path or "")
    home = os.path.expanduser("~")
    if home != "/" and (path == home or path.startswith(home + "/")):
        return "~" + path[len(home):]
    return path


def _plural(count, word):
    return f"{count} {word}{'' if count == 1 else 's'}"


def _when(stamp):
    try:
        return time.strftime("%d %b %H:%M", time.localtime(float(stamp)))
    except (TypeError, ValueError, OverflowError, OSError):
        return "?"


def _folders(payload):
    return {row.get("id"): row.get("root", "") for row in payload or [] if isinstance(row, dict)}


def index_summary(report, root=""):
    """Describe a finished index report: what is ready and what was skipped."""
    sources = (report or {}).get("sources") if isinstance(report, dict) else None
    if not isinstance(sources, list) or not sources:
        return f"Finished reading {short(root) or 'the folder'}."
    documents = sum(int(item.get("documents") or 0) for item in sources)
    issues = sum(len(item.get("issues") or []) for item in sources)
    removed = sum(int(item.get("removed") or 0) for item in sources)
    text = f"Ready: {short(root) or 'your folder'} · {_plural(documents, 'file')} indexed."
    if issues:
        text += f" {_plural(issues, 'file')} could not be read; /jobs shows why."
    if removed:
        text += f" {_plural(removed, 'file')} no longer there were dropped."
    return text


def describe(operation, payload, snapshot=None):
    """Return (who, text) for a finished command, or None to show raw details."""
    folders = _folders((snapshot or {}).get("privacy", {}).get("sources"))
    if operation == "add" and isinstance(payload, dict):
        root = short(payload.get("root"))
        if payload.get("index"):
            return "Files", index_summary(payload["index"], root)
        return "Files", (f"Added {root}. FileMem is reading its files in the background; "
                         "you can ask questions meanwhile. You will see a message when it is done.")
    if operation == "sources" and isinstance(payload, list):
        active = [row for row in payload if row.get("active")]
        if not active:
            return "Files", "No folders yet. Add one with /add FOLDER, for example /add ~/Documents"
        lines = [f"#{number}  {short(row.get('root'))}" for number, row in enumerate(active, 1)]
        return "Files", "Folders FileMem reads:\n" + "\n".join(lines)
    if operation == "schedule_index" and isinstance(payload, dict):
        count = len(payload.get("jobs") or [])
        return "Files", (f"Checking {_plural(count, 'folder')} for new and changed files in the "
                         "background." if count else "Nothing to check: add a folder first.")
    if operation == "job_list" and isinstance(payload, dict):
        jobs = payload.get("jobs") or []
        if not jobs:
            return "Files", "Nothing is being indexed."
        lines = [f"{_when(job.get('updated_at'))}  {job.get('state', '?'):<10} "
                 f"{short(folders.get(job.get('source_id'), job.get('source_id', '')))}"
                 f"  {job.get('id', '')}" for job in jobs[:20]]
        return "Files", "Indexing jobs (newest first). /jobs ID shows one:\n" + "\n".join(lines)
    if operation == "job_show" and isinstance(payload, dict):
        state = payload.get("state")
        root = folders.get(payload.get("source_id"), "")
        if state == "completed":
            return "Files", index_summary(payload.get("result"), root)
        if state == "failed":
            return "Error", f"Reading {short(root) or 'the folder'} failed: {payload.get('error') or 'unknown error'}"
        return "Files", f"Indexing {short(root) or 'the folder'}: {state}."
    if operation == "memories" and isinstance(payload, list):
        if not payload:
            return "Notes", "No notes yet. /remember TEXT saves one."
        return "Notes", "\n".join(f"• {row.get('text', '')}" for row in payload[:30])
    if operation == "remember" and isinstance(payload, dict):
        return "Notes", "Saved. FileMem can use this note in later answers; /memory lists notes."
    if operation == "session_list" and isinstance(payload, dict):
        sessions = payload.get("sessions") or []
        if not sessions:
            return "Chat", "No saved chats. /save confirm keeps the current one."
        lines = [f"{_when(row.get('updated_at'))}  /resume {row.get('id')}" for row in sessions[:20]]
        return "Chat", "Saved chats:\n" + "\n".join(lines)
    if operation == "catalog" and isinstance(payload, dict):
        files = payload.get("files") or []
        if not files:
            return "Files", "No files indexed yet."
        names = [f"• {row.get('path') or row.get('name')}" for row in files[:30]]
        more = len(files) - 30 if len(files) > 30 else 0
        tail = f"\n… and {more} more" if more or payload.get("truncated") else ""
        return "Files", f"{_plural(len(files), 'file')}:\n" + "\n".join(names) + tail
    if operation == "configure":
        return "Settings", "Saved."
    if operation == "privacy" and isinstance(payload, dict):
        local = payload.get("local_connection")
        endpoint = payload.get("endpoint") or "none"
        lines = [f"Model: {endpoint} ({'on this computer' if local else 'online'})"]
        if not local:
            approvals = payload.get("approvals") or {}
            for subject, label in (("approval.queries", "Your questions"),
                                   ("approval.memories", "Your notes")):
                sent = approvals.get(subject) == payload.get("endpoint")
                lines.append(f"{label}: {'sent' if sent else 'not sent yet'}")
        for number, row in enumerate([row for row in payload.get("sources") or []
                                      if row.get("active")], 1):
            if local:
                status = "read on this computer"
            elif row.get("approved_destination") == payload.get("endpoint"):
                status = "passages may be sent"
            else:
                status = f"not sent: /approve #{number}"
            lines.append(f"#{number}  {short(row.get('root'))}: {status}")
        if not local:
            lines.append("/approve queries · /approve memories · /approve #N allows sending.")
        return "Privacy", "\n".join(lines)
    return None


def details(operation, payload):
    """Fallback for results without a plain description."""
    return operation.replace("_", " ").capitalize(), json.dumps(payload, indent=2, ensure_ascii=False)
