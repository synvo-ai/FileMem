"""Event-time and calendar-recurrence interpretation for derived events."""

import re
from datetime import datetime, timedelta, timezone
from filemem.files.calendar_time import calendar_recurrence_start, calendar_timezones, normalize_calendar_annotation, parse_iso, valid_calendar_wall_time


def event_time_ns(value):
    if not isinstance(value, str):
        return None
    raw = value.strip()
    weekday_suffix = re.search(
        r"\s+\((Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\)$",
        raw,
        flags=re.IGNORECASE,
    )
    expected_weekday = weekday_suffix.group(1).casefold() if weekday_suffix else None
    if weekday_suffix:
        raw = raw[:weekday_suffix.start()].rstrip()
    candidates = (raw, raw.replace("Z", "+00:00"))
    moment = None
    for candidate in candidates:
        try:
            moment = datetime.fromisoformat(candidate)
            break
        except ValueError:
            continue
    if moment is None:
        normalized = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", raw, flags=re.IGNORECASE)
        for fmt in (
            "%Y:%m:%d %H:%M:%S", "%Y:%m:%d",
            "%d %b %Y", "%d %B %Y", "%B %d, %Y", "%b %d, %Y",
            "%m/%d/%Y", "%d/%m/%Y",
        ):
            try:
                moment = datetime.strptime(normalized, fmt)
                break
            except ValueError:
                continue
    if moment is None:
        return None
    if expected_weekday and moment.strftime("%A").casefold() != expected_weekday:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    try:
        return int(moment.timestamp() * 1_000_000_000)
    except (OverflowError, OSError, ValueError):
        return None

def media_capture_time(value, offset=None):
    """EXIF capture time: an instant only with an explicit offset, else wall time."""
    if not isinstance(value, str):
        return None, None
    raw = value.strip().rstrip("\x00")
    match = re.fullmatch(r"(\d{4})[:-](\d{2})[:-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:\.\d+)?", raw)
    if match is None:
        start = event_time_ns(raw)
        explicit = re.search(r"(?:Z|[+-]\d{2}:?\d{2})$", raw) is not None
        if explicit and start is not None:
            return start, None
        try:
            naive = datetime.fromisoformat(raw)
        except ValueError:
            return None, None
        return (None, naive.isoformat()) if naive.tzinfo is None else (None, None)
    try:
        wall = datetime(*(int(part) for part in match.groups()))
    except ValueError:
        return None, None
    if isinstance(offset, str) and re.fullmatch(r"[+-]\d{2}:\d{2}", offset.strip()):
        moment = datetime.fromisoformat(wall.isoformat() + offset.strip())
        return int(moment.timestamp()) * 1_000_000_000, None
    return None, wall.isoformat()

def timestamp(nanoseconds):
    """Render a stat timestamp for metadata indexing; None stays omitted."""
    if nanoseconds is None:
        return None
    try:
        return datetime.fromtimestamp(
            nanoseconds / 1_000_000_000, timezone.utc
        ).isoformat()
    except (OverflowError, OSError, ValueError):
        return None

def iso_to_ns(text):
    """Parse a deterministic ISO timestamp to epoch nanoseconds; None if unusable."""
    if not isinstance(text, str) or not text:
        return None
    value = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1_000_000_000)

def calendar_dates(value):
    dates = set()
    for raw in str(value or "").split(","):
        raw = raw.strip()
        if len(raw) == 8 and raw.isdigit():
            raw = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}T00:00:00+00:00"
        elif len(raw) >= 15 and raw[8] == "T" and raw[:8].isdigit():
            suffix = "+00:00" if raw.endswith("Z") else ""
            body = raw[:-1] if suffix else raw
            raw = f"{body[:4]}-{body[4:6]}-{body[6:8]}T{body[9:11]}:{body[11:13]}:{body[13:15]}{suffix}"
        elif raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            continue
        dates.add(parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc))
    return dates

def calendar_ledger_annotations(annotations):
    """Reconcile same-document explicit exceptions before projecting occurrences."""
    zones = calendar_timezones(annotations)
    annotations = [normalize_calendar_annotation(item, zones) for item in annotations]
    def group(item):
        uid = item.get("uid")
        return (item.get("component", "VEVENT"), uid) if isinstance(uid, str) and uid else None

    replaced, overrides, unavailable = {}, {}, set()
    bases = {}
    for item in annotations:
        if not isinstance(item, dict) or item.get("kind") != "calendar_event":
            continue
        key = group(item)
        if key is None:
            continue
        # A master and its RECURRENCE-ID overrides must share one time basis;
        # a wall-clock id cannot be matched to an instant series or vice versa.
        basis = item.get("calendar_recurrence_basis") if item.get("recurrence_id") else item.get("calendar_basis")
        if basis in ("instant", "date", "floating"):  # unknown masters stay unknown
            bases.setdefault(key, set()).add(basis)
        if item.get("calendar_unresolved_exception"):
            unavailable.add(key)
            continue
        recurrence_id = item.get("recurrence_id")
        if recurrence_id:
            moments = calendar_dates(recurrence_id)
            if len(moments) != 1 or item.get("recurrence_range"):
                unavailable.add(key)
                continue
            moment = next(iter(moments))
            replaced.setdefault(key, set()).add(moment)
            overrides.setdefault((key, moment), []).append(item)
        elif str(item.get("status") or "").upper() == "CANCELLED":
            unavailable.add(key)
    unavailable.update(key for key, values in bases.items() if len(values) > 1)

    for item in annotations:
        if not isinstance(item, dict) or item.get("kind") != "calendar_event":
            yield item
            continue
        key = group(item)
        if (key in unavailable or item.get("calendar_unresolved_exception")
                or str(item.get("status") or "").upper() == "CANCELLED"):
            continue
        if item.get("recurrence_id"):
            moments = calendar_dates(item["recurrence_id"])
            if len(moments) != 1 or len(overrides.get((key, next(iter(moments))), [])) != 1:
                continue
            yield {**item, "rrule": None, "rdate": None}
        else:
            excluded = calendar_dates(item.get("exdate")) | replaced.get(key, set())
            yield {**item, "exdate": ",".join(d.isoformat() for d in sorted(excluded))}

def calendar_recurrences(start_text, end_text, rule, rdates=None, exdates=None, tzid=None, zone=None):
    """Expand bounded DAILY/WEEKLY RRULEs with explicit date exceptions."""
    if not isinstance(start_text, str) or (rule is not None and not isinstance(rule, str)):
        return ()
    start = calendar_recurrence_start(start_text, tzid, zone)
    if start is None:
        return ()
    end = None
    if isinstance(end_text, str):
        try:
            end = datetime.fromisoformat(end_text.replace("Z", "+00:00"))
            if end.tzinfo is None:
                end = end.replace(tzinfo=timezone.utc)
            if tzid or zone is not None:
                end = end.astimezone(start.tzinfo)
        except ValueError:
            end = None
    duration = (end.astimezone(timezone.utc) - start.astimezone(timezone.utc)
                if end is not None and end.astimezone(timezone.utc) >= start.astimezone(timezone.utc) else None)
    fields = {}
    valid_fields = True
    for item in rule.split(";") if rule else ():
        key, separator, value = item.partition("=")
        key = key.upper()
        if not separator or not key or not value or key in fields:
            valid_fields = False
        else:
            fields[key] = value
    supported_frequency = (
        valid_fields and fields.get("FREQ") in {"DAILY", "WEEKLY"}
        and not (set(fields) - {"FREQ", "INTERVAL", "COUNT", "UNTIL", "BYDAY"})
        and not (fields.get("FREQ") == "DAILY" and "BYDAY" in fields)
    )
    try:
        interval = int(fields.get("INTERVAL", "1"))
        if not 1 <= interval <= 365:
            supported_frequency = False
    except ValueError:
        interval = 1
        supported_frequency = False
    try:
        count = min(int(fields["COUNT"]), 256) if "COUNT" in fields else None
        if count is not None and count <= 0:
            supported_frequency = False
    except ValueError:
        count = None
        supported_frequency = False
    until = None
    if fields.get("UNTIL"):
        raw = fields["UNTIL"]
        if len(raw) == 8 and raw.isdigit():
            raw = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}T23:59:59+00:00"
        elif raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            until = parse_iso(raw)
            if until.tzinfo is None:
                until = until.replace(tzinfo=timezone.utc)
        except ValueError:
            supported_frequency = False
    excluded = calendar_dates(exdates)
    explicit = calendar_dates(rdates)
    if not supported_frequency and not explicit:
        return ()
    horizon = start + timedelta(days=366)
    candidates = []
    maximum = min(255, count - 1) if count is not None else 255
    byday = []
    if fields.get("FREQ") == "WEEKLY" and fields.get("BYDAY"):
        weekday_numbers = {name: number for number, name in enumerate(("MO", "TU", "WE", "TH", "FR", "SA", "SU"))}
        weekdays = fields["BYDAY"].split(",")
        if any(item not in weekday_numbers for item in weekdays):
            supported_frequency = False
        byday = sorted({weekday_numbers[item] for item in weekdays if item in weekday_numbers})
    if byday and supported_frequency:
        week_start = (start - timedelta(days=start.weekday())).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        week = 0
        generated = 0
        while generated < maximum:
            base = week_start + timedelta(days=7 * interval * week)
            for weekday in byday:
                candidate = base + timedelta(days=weekday, hours=start.hour, minutes=start.minute, seconds=start.second, microseconds=start.microsecond)
                if candidate <= start:
                    continue
                if candidate > horizon or (until is not None and candidate > until):
                    continue
                if not valid_calendar_wall_time(candidate):
                    continue
                generated += 1
                if candidate.astimezone(timezone.utc) not in excluded:
                    candidates.append(candidate)
                if generated >= maximum:
                    break
            if base > horizon:
                break
            week += 1
    elif supported_frequency:
        step = timedelta(days=interval * (7 if fields["FREQ"] == "WEEKLY" else 1))
        index = 1
        generated = 0
        while generated < maximum:
            candidate = start + step * index
            index += 1
            if candidate > horizon or (until is not None and candidate > until):
                break
            if not valid_calendar_wall_time(candidate):
                continue
            generated += 1
            if candidate.astimezone(timezone.utc) not in excluded:
                candidates.append(candidate)
    candidates.extend(item for item in explicit if item <= horizon and item not in excluded
                      and item != start.astimezone(timezone.utc))
    candidates = sorted({item.astimezone(timezone.utc) for item in candidates})[:255]
    instances = []
    for occurrence, candidate in enumerate(candidates, 1):
        candidate_end = candidate + duration if duration is not None else None
        instances.append((occurrence, candidate.isoformat(), candidate_end.isoformat() if candidate_end else None))
    return tuple(instances)
