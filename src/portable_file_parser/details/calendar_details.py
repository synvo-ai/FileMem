"""Bounded iCalendar structure preserving repeated properties and their parameters."""
from __future__ import annotations

import re
from datetime import datetime


def _split(value: str, delimiter: str) -> list[str]:
    parts, start, quoted, escaped = [], 0, False, False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == delimiter and not quoted:
            parts.append(value[start:index])
            start = index + 1
    parts.append(value[start:])
    return parts


def _text(value: str) -> str:
    return re.sub(r"\\([nN,;\\])", lambda match: "\n" if match[1].lower() == "n" else match[1], value)


def _time(value: str, parameters: dict) -> dict:
    date_only = parameters.get("VALUE") == ["DATE"] or bool(re.fullmatch(r"\d{8}", value))
    timezone = parameters.get("TZID", [None])[0]
    mode = "date" if date_only else "utc" if value.endswith("Z") else "zoned" if timezone else "floating"
    try:
        pattern = "%Y%m%d" if date_only else "%Y%m%dT%H%M%SZ" if mode == "utc" else "%Y%m%dT%H%M%S"
        parsed = datetime.strptime(value, pattern)
        iso = parsed.date().isoformat() if date_only else parsed.isoformat() + ("Z" if mode == "utc" else "")
    except ValueError:
        iso = value
    return {"value": iso, "kind": mode, "tzid": timezone}


def parse_calendar(text: str, max_properties: int, max_depth: int = 64) -> tuple[dict, list[str]]:
    roots, stack, warnings = [], [], []
    count = 0
    for line in re.sub(r"\r?\n[ \t]", "", text).splitlines():
        if not line:
            continue
        pieces = _split(line, ":")
        if len(pieces) < 2:
            warnings.append("Malformed calendar content line was skipped.")
            continue
        head, raw = pieces[0], ":".join(pieces[1:])
        if head.upper() == "BEGIN":
            count += 1
            if len(stack) >= max_depth or count > max_properties:
                warnings.append("Calendar component/property limit reached; parsing stopped.")
                break
            node = {"type": raw.upper(), "properties": {}, "property_items": [], "children": []}
            (stack[-1]["children"] if stack else roots).append(node)
            stack.append(node)
        elif head.upper() == "END":
            if stack and stack[-1]["type"] == raw.upper():
                stack.pop()
            else:
                warnings.append("Mismatched calendar END marker.")
        elif stack:
            count += 1
            if count > max_properties:
                warnings.append("Calendar component/property limit reached; parsing stopped.")
                break
            tokens = _split(head, ";")
            name, parameters = tokens[0].upper(), {}
            for token in tokens[1:]:
                key, separator, value = token.partition("=")
                if separator:
                    parameters.setdefault(key.upper(), []).extend(
                        item.strip('"').replace("^n", "\n").replace("^'", '"').replace("^^", "^")
                        for item in _split(value, ",")
                    )
            item = {"name": name, "value": _text(raw), "raw_value": raw, "parameters": parameters}
            if name in {"DTSTART", "DTEND", "DUE", "DTSTAMP", "CREATED", "LAST-MODIFIED", "RECURRENCE-ID", "COMPLETED", "RDATE", "EXDATE"}:
                item["times"] = [_time(value, parameters) for value in _split(raw, ",")]
            stack[-1]["property_items"].append(item)
            stack[-1]["properties"].setdefault(name, []).append(item["value"])
    if stack:
        warnings.append("Calendar contains incomplete components; partial structure retained.")

    components = []
    def visit(node):
        if node["type"] != "VCALENDAR":
            components.append(node)
        for child in node["children"]:
            visit(child)
    for root in roots:
        visit(root)
    return {"calendars": roots, "components": components, "parser": "bounded_icalendar_structure", "recurrence_expanded": False}, list(dict.fromkeys(warnings))


def calendar_markdown(content: dict) -> str:
    lines = []
    labels = {"DTSTART": "Start", "DTEND": "End (exclusive)", "DUE": "Due", "RRULE": "Recurrence rule", "RDATE": "Additional dates", "EXDATE": "Excluded dates", "RECURRENCE-ID": "Recurrence instance", "TRIGGER": "Trigger", "ATTENDEE": "Attendee", "ORGANIZER": "Organizer"}

    def render(node, level):
        properties = node.get("properties", {})
        title = next(iter(properties.get("SUMMARY", properties.get("X-WR-CALNAME", []))), None)
        if node["type"] == "VCALENDAR":
            if title:
                lines.append(f"# {title}")
        else:
            lines.append(f"{'#' * min(level, 6)} {title or node['type']}")
        for item in node.get("property_items", []):
            name = item["name"]
            if name in {"SUMMARY", "X-WR-CALNAME"}:
                continue
            if name == "DESCRIPTION":
                lines.extend(["", item["value"], ""])
                continue
            if "times" in item:
                values = []
                for time in item["times"]:
                    context = "all-day" if time["kind"] == "date" else "UTC" if time["kind"] == "utc" else time["tzid"] if time["kind"] == "zoned" else "floating; timezone unspecified"
                    values.append(f"{time['value']} ({context})")
                value = ", ".join(values)
            else:
                value = item["value"]
            parameters = item.get("parameters", {})
            detail = "; ".join(f"{key}={', '.join(values)}" for key, values in parameters.items() if key not in {"TZID", "VALUE"})
            lines.append(f"- {labels.get(name, name.replace('-', ' ').title())}: {value}" + (f" [{detail}]" if detail else ""))
        lines.append("")
        for child in node.get("children", []):
            render(child, level + 1 if node["type"] != "VCALENDAR" else 2)
    for calendar in content.get("calendars", []):
        render(calendar, 1)
    return "\n".join(lines).strip()
