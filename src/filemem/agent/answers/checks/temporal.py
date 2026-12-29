"""Dates, clocks and time zones stated in answers and calendar evidence."""

import re
from datetime import date, datetime


TEMPORAL_TOKEN = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:[01]?\d|2[0-3]):[0-5]\d(?:\s?[AP]M)?)\b",
    re.I,
)


def temporal_tokens(text):
    """Return normalized date/time literals for the bounded event guard."""
    return tuple(
        token.casefold().replace("/", "-")
        for token in TEMPORAL_TOKEN.findall(text or "")
    )


MONTH_NUMBER = {
    name.casefold(): index
    for index, name in enumerate((
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ), 1)
}
MONTH_NUMBER.update({key[:3]: value for key, value in tuple(MONTH_NUMBER.items())})
MONTH_NUMBER["sept"] = 9
EXPLICIT_MONTH_DATE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
    re.I,
)
EXPLICIT_ISO_DATETIME = re.compile(
    r"(?<!\w)\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d+)?)?(?:[Zz]|[+-]\d{2}:\d{2})?(?![\w:])"
)
EXPLICIT_ISO_DATE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
EXPLICIT_COMPACT_DATE = re.compile(r"\b(\d{4})(\d{2})(\d{2})T\d{6}Z?\b", re.I)
EXPLICIT_COMPACT_ALL_DAY_DATE = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)")
EXPLICIT_COMPACT_CLOCK = re.compile(r"\b\d{8}T([01]\d|2[0-3])([0-5]\d)\d{2}Z?\b", re.I)
EXPLICIT_CLOCK = re.compile(
    r"\b(\d{1,2})(?::([0-5]\d)|\.([0-5]\d))?\s*([ap])\.?m\.?\b|"
    r"\b([01]?\d|2[0-3]):([0-5]\d)\b",
    re.I,
)
EXPLICIT_CLOCK_RANGE_END_PERIOD = re.compile(
    r"\b(?P<start_hour>\d{1,2})(?::(?P<start_minute>[0-5]\d)|\.(?P<start_dot_minute>[0-5]\d))?"
    r"\s*(?:[-–—]|\bto\b)\s*"
    r"(?P<end_hour>\d{1,2})(?::(?P<end_minute>[0-5]\d)|\.(?P<end_dot_minute>[0-5]\d))?"
    r"\s*(?P<period>[ap])\.?m\.?\b",
    re.I,
)
QUESTION_SCOPE_NONASSERTION = re.compile(
    r"\b(?:does\s+not|doesn't|did\s+not|didn't|cannot|can['’]t|"
    r"could\s+not|couldn't|was\s+unable\s+to|were\s+unable\s+to)\s+"
    r"(?:establish|confirm|verify|determine|show|state|support)\b"
    r"(?:(?!\b(?:and|but|however|although|yet|so|therefore)\b)[^.;!?]){0,120}",
    re.I,
)
# Common unambiguous zone abbreviations mapped to IANA zones. Conversions use
# the cited calendar record's own TZID; an unknown zone or abbreviation stays
# unverified rather than being guessed.
ZONE_ABBREVIATIONS = {
    "UTC": "UTC", "GMT": "UTC",
    "EDT": "America/New_York", "EST": "America/New_York",
    "CDT": "America/Chicago", "CST": "America/Chicago",
    "MDT": "America/Denver", "MST": "America/Denver",
    "PDT": "America/Los_Angeles", "PST": "America/Los_Angeles",
    "BST": "Europe/London", "CET": "Europe/Paris", "CEST": "Europe/Paris",
    "JST": "Asia/Tokyo", "KST": "Asia/Seoul", "SGT": "Asia/Singapore",
    "HKT": "Asia/Hong_Kong", "AEST": "Australia/Sydney", "AEDT": "Australia/Sydney",
}
ZONED_DTSTART = re.compile(
    r"^[ \t]*DTSTART((?:;[^:\n]*)?):(\d{8}T\d{6})(Z?)",
    re.IGNORECASE | re.MULTILINE,
)
ZONE_QUALIFIED_CLOCK = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\s*("
    + "|".join(sorted(ZONE_ABBREVIATIONS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
RECORD_METADATA_LINE = re.compile(r"\s*(?:CREATED|DTSTAMP|LAST-MODIFIED)\s*:", re.I)
RECORD_METADATA_CLAIM = re.compile(
    r"\b(?:creat\w*|modif\w*|updat\w*|edit\w*|stamp\w*|saved|generated|last\s+changed)\b",
    re.IGNORECASE,
)


def calendar_support_text(text, claim_line):
    """Calendar record metadata supports only claims about the record itself.

    CREATED/DTSTAMP/LAST-MODIFIED say when the record was written, not when an
    activity occurred, so they are withheld from event/activity claims. A cited
    line that is explicitly about creation/modification keeps those fields.
    """
    if RECORD_METADATA_CLAIM.search(claim_line or ""):
        return text or ""
    return "\n".join(
        value for value in (text or "").splitlines()
        if not RECORD_METADATA_LINE.match(value)
    )


def zone_qualified_clocks(line):
    """Return (HH:MM, abbreviation) pairs for explicit clock+zone mentions."""
    result = []
    for match in ZONE_QUALIFIED_CLOCK.finditer(line or ""):
        hour, minute, meridiem, zone = match.groups()
        if minute is None and meridiem is None:
            continue
        hour, minute = int(hour), int(minute or 0)
        if meridiem:
            if not 1 <= hour <= 12:
                continue
            hour = hour % 12 + (12 if meridiem.lower().startswith("p") else 0)
        if hour > 23 or minute > 59:
            continue
        result.append((f"{hour:02d}:{minute:02d}", zone.upper()))
    return result


def zoned_clock_conversions(source_text, abbreviation):
    """Convert each zoned DTSTART in a calendar record to the named zone."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    target_name = ZONE_ABBREVIATIONS.get((abbreviation or "").upper())
    if target_name is None:
        return set()
    converted = set()
    for parameters, stamp, utc in ZONED_DTSTART.findall(source_text or ""):
        tzid = re.search(r";TZID=([^;]+)", parameters, re.IGNORECASE)
        tzid = tzid.group(1) if tzid else ""
        try:
            if utc:
                origin = ZoneInfo("UTC")
            elif tzid:
                origin = ZoneInfo(tzid.strip().strip('"'))
            else:
                continue  # Floating local time has no declared zone.
            moment = datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=origin)
            local = moment.astimezone(ZoneInfo(target_name))
        except (ValueError, ZoneInfoNotFoundError):
            continue
        converted.add(f"{local.hour:02d}:{local.minute:02d}")
    return converted


def explicit_temporal_claims(text):
    """Normalize explicit dates and clocks for citation-local support checks."""
    values = set()
    shorthand_range_starts = set()

    def add_date(year, month, day):
        try:
            parsed = date(int(year), int(month), int(day))
            values.add(("date", parsed.isoformat()))
            values.add(("month-day", f"{parsed.month:02d}-{parsed.day:02d}"))
        except (TypeError, ValueError):
            return

    # ISO's T joins two word characters, so the standalone date/clock
    # patterns cannot recover the actual literals at that boundary. Parse
    # the complete timestamp without converting its declared timezone.
    timestamp_spans = []
    for match in EXPLICIT_ISO_DATETIME.finditer(text or ""):
        timestamp_spans.append(match.span())
        try:
            stamp = datetime.fromisoformat(match.group().upper().replace("Z", "+00:00"))
        except ValueError:
            continue
        add_date(stamp.year, stamp.month, stamp.day)
        values.add(("time", f"{stamp.hour:02d}:{stamp.minute:02d}"))

    for match in EXPLICIT_ISO_DATE.finditer(text or ""):
        add_date(*match.groups())
    for match in EXPLICIT_COMPACT_DATE.finditer(text or ""):
        add_date(*match.groups())
    for match in EXPLICIT_COMPACT_ALL_DAY_DATE.finditer(text or ""):
        add_date(*match.groups())
    for match in EXPLICIT_COMPACT_CLOCK.finditer(text or ""):
        values.add(("time", f"{int(match.group(1)):02d}:{int(match.group(2)):02d}"))
    for match in EXPLICIT_MONTH_DATE.finditer(text or ""):
        month_name, day, year = match.groups()
        month = MONTH_NUMBER[month_name.casefold()]
        if year:
            add_date(year, month, day)
        else:
            try:
                parsed_day = date(2000, month, int(day)).day
            except (TypeError, ValueError):
                continue
            values.add(("month-day", f"{month:02d}-{parsed_day:02d}"))

    for match in EXPLICIT_CLOCK_RANGE_END_PERIOD.finditer(text or ""):
        start_hour = int(match.group("start_hour"))
        end_hour = int(match.group("end_hour"))
        # In a range such as “2:30–4:00 pm”, the shared period applies to both
        # endpoints. Leave ranges that cross an omitted period unresolved; the
        # answer must spell out the first endpoint's meridiem in that case.
        if not (1 <= start_hour <= 12 and 1 <= end_hour <= 12):
            continue
        if start_hour > end_hour and start_hour != 12:
            continue
        period = match.group("period").casefold()
        hour = start_hour % 12 + (12 if period == "p" else 0)
        minute = int(match.group("start_minute") or match.group("start_dot_minute") or 0)
        values.add(("time", f"{hour:02d}:{minute:02d}"))
        shorthand_range_starts.add(match.start("start_hour"))

    for match in EXPLICIT_CLOCK.finditer(text or ""):
        # Do not read seconds or a timezone offset as another wall clock.
        if any(start <= match.start() < end for start, end in timestamp_spans):
            continue
        if match.group(1) is not None:
            hour = int(match.group(1)) % 12
            if match.group(4).casefold() == "p":
                hour += 12
            minute = int(match.group(2) or match.group(3) or 0)
        else:
            if match.start(5) in shorthand_range_starts:
                continue
            hour, minute = int(match.group(5)), int(match.group(6))
        values.add(("time", f"{hour:02d}:{minute:02d}"))
    return values
