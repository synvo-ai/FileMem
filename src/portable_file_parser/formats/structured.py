from __future__ import annotations

import email
import email.parser
import email.policy
import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

from portable_file_parser.models import Limits
from portable_file_parser.utils import json_safe, read_text, safe_name, relative_path


def _plain_html(html_text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html_text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return html.unescape(re.sub(r"\s+", " ", text)).strip()


def parse_eml(path: Path, limits: Limits, derive_dir: Path | None = None, attachment_parser=None) -> tuple[dict, list[str], list[dict]]:
    with path.open("rb") as stream:
        message = email.parser.BytesParser(policy=email.policy.default).parse(stream)
    bodies: list[dict[str, Any]] = []
    attachments: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    warnings = [str(defect) for defect in message.defects]
    def parts(node):
        pending = [(node, "mime:1", 0)]
        visited = 0
        while pending:
            part, locator, depth = pending.pop()
            visited += 1
            if visited > 1000:
                warnings.append("MIME part limit reached; remaining parts omitted.")
                break
            if depth > 32:
                warnings.append(f"{locator}: MIME depth limit reached; part omitted.")
                continue
            attached = (part.get_content_disposition() == "attachment"
                        or part.get_filename() or part.get_content_type() == "message/rfc822")
            if attached or not part.is_multipart():
                yield part, locator
                continue
            children = list(part.iter_parts())
            selected = list(range(len(children)))
            if part.get_content_type() == "multipart/alternative":
                candidates = [i for i, child in enumerate(children)
                              if child.get_content_disposition() != "attachment"
                              and not child.get_filename()]
                preferred = next((i for i in candidates if children[i].get_content_type() == "text/plain"),
                                 candidates[-1] if candidates else None)
                selected = [i for i in selected if i not in candidates or i == preferred]
                warnings.append(f"{locator}: one multipart alternative selected; plain text preferred.")
            pending.extend((children[i], f"{locator}.{i + 1}", depth + 1) for i in reversed(selected))

    remaining_chars = max(0, limits.max_text_chars)
    remaining_bytes = min(4 * 1024 * 1024, remaining_chars * 4)
    for index, (part, locator) in enumerate(parts(message)):
        if part.is_multipart() and part.get_content_type() != "message/rfc822":
            continue
        if part.get_content_type() == "message/rfc822":
            nested = part.get_payload()
            payload = nested[0].as_bytes() if isinstance(nested, list) and nested else b""
        else:
            payload = part.get_payload(decode=True) or b""
        content_type = part.get_content_type()
        disposition = part.get_content_disposition()
        filename = part.get_filename()
        if disposition == "attachment" or filename or content_type == "message/rfc822" or not content_type.startswith("text/"):
            if len(attachments) >= limits.max_attachments:
                notice = "Attachment count limit reached; additional attachments omitted."
                if notice not in warnings:
                    warnings.append(notice)
                continue
            filename = filename or (f"message-{index}.eml" if content_type == "message/rfc822" else f"unnamed-{index}")
            item = {
                "index": index,
                "locator": locator,
                "filename": filename,
                "content_type": content_type,
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "disposition": disposition,
                "content_id": str(part.get("Content-ID", "")) or None,
            }
            if attachment_parser is not None:
                item["parsed_file"] = attachment_parser(payload, filename, item)
            if derive_dir is not None and len(payload) <= limits.max_attachment_bytes:
                derive_dir.mkdir(parents=True, exist_ok=True)
                destination = derive_dir / f"attachment-{index}-{safe_name(filename or 'unnamed')}"
                destination.write_bytes(payload)
                item["extracted_path"] = relative_path(destination)
                artifacts.append({"kind": "email_attachment", "path": relative_path(destination)})
            elif len(payload) > limits.max_attachment_bytes:
                warnings.append(f"Attachment {filename or index} exceeded extraction limit.")
            attachments.append(item)
            continue
        charset = part.get_content_charset() or "utf-8"
        if len(payload) > remaining_bytes:
            payload = payload[:remaining_bytes]
            warnings.append(f"{locator}: email body truncated by decoded byte limit.")
        remaining_bytes -= len(payload)
        try:
            text = payload.decode(charset)
        except (LookupError, UnicodeError):
            text = payload.decode("utf-8", errors="replace")
            warnings.append(f"{locator}: unknown/invalid charset; partial text after replacement decoding.")
        if "\x00" in text:
            warnings.append(f"{locator}: binary email body omitted.")
            continue
        if len(text) > remaining_chars:
            text = text[:remaining_chars]
            warnings.append(f"{locator}: email body truncated by configured text limit.")
        remaining_chars -= len(text)
        original_html = text if content_type == "text/html" else None
        if content_type == "text/html":
            text = _plain_html(text)
        bodies.append({
            "content_type": content_type,
            "locator": locator,
            "text": text,
            "original_html": original_html,
        })
    headers = {key: str(value) for key, value in message.items()}
    return {"headers": headers, "bodies": bodies, "attachments": attachments}, warnings, artifacts


def parse_ics(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    from portable_file_parser.details.calendar_details import parse_calendar

    byte_limit = limits.max_text_chars * 4
    with path.open("rb") as stream:
        data = stream.read(byte_limit + 1)
    truncated = len(data) > byte_limit
    data = data[:byte_limit]
    content, warnings = parse_calendar(data.decode("utf-8-sig", errors="replace"), limits.max_cells)
    if truncated:
        warnings.append("ICS input was truncated by configured limits.")
    return content, warnings


def parse_ipynb(path: Path, limits: Limits) -> tuple[dict, list[str]]:
    text, encoding, truncated = read_text(path, limits.max_text_chars)
    if truncated:
        return {
            "text": text,
            "encoding": encoding,
            "executed": False,
        }, ["Notebook exceeded text limits and was not decoded completely."]
    notebook = json.loads(text)
    warnings: list[str] = []
    cells = []
    for index, cell in enumerate(notebook.get("cells", [])):
        source = cell.get("source", [])
        source_text = "".join(source) if isinstance(source, list) else str(source)
        outputs = []
        for output in cell.get("outputs", []):
            item = {"output_type": output.get("output_type")}
            for key in ("name", "text", "execution_count", "ename", "evalue", "traceback", "data", "metadata"):
                if key in output:
                    item[key] = json_safe(output[key])
            outputs.append(item)
        cells.append({
            "index": index,
            "cell_type": cell.get("cell_type"),
            "source": source_text,
            "execution_count": cell.get("execution_count"),
            "outputs": outputs,
            "metadata": json_safe(cell.get("metadata", {})),
        })
    if len(cells) > limits.max_rows:
        cells = cells[: limits.max_rows]
        warnings.append("Notebook cells were truncated by configured limits.")
    return {
        "nbformat": notebook.get("nbformat"),
        "nbformat_minor": notebook.get("nbformat_minor"),
        "metadata": json_safe(notebook.get("metadata", {})),
        "cells": cells,
        "executed": False,
        "encoding": encoding,
    }, warnings
