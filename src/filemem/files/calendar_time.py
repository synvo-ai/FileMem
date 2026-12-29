"""Calendar time interpretation at the application boundary, without model/network I/O.

Three time bases are kept distinct and never converted into one another:

* ``instant`` -- UTC, an IANA ``TZID`` or a ``TZID`` defined by an in-file
  ``VTIMEZONE`` whose observances this module can evaluate exactly;
* ``date`` / ``floating`` -- RFC 5545 wall dates/times with no zone. They are
  expanded in wall-clock arithmetic and carried as wall values, never as UTC;
* ``unknown`` -- anything else (unknown/unsupported zone definitions).
"""
import re
from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WALL_BASES = frozenset({"date", "floating"})
_OFFSET = re.compile(r"^([+-])(\d{2})(\d{2})(\d{2})?$")
_BYDAY = re.compile(r"^([+-]?\d{1,2})?(MO|TU|WE|TH|FR|SA|SU)$")
_WEEKDAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
MAX_OBSERVANCES = 64
MAX_RDATES = 256


def _offset(text):
    match = _OFFSET.match(str(text or "").strip())
    if match is None:
        raise ValueError("invalid_offset")
    sign, hours, minutes, seconds = match.groups()
    value = timedelta(hours=int(hours), minutes=int(minutes), seconds=int(seconds or 0))
    if value >= timedelta(hours=24):
        raise ValueError("invalid_offset")
    return -value if sign == "-" else value


def _wall(text):
    """Parse a naive local date-time (basic or extended ISO form)."""
    raw = str(text or "").strip()
    if not raw or raw.endswith("Z") or "+" in raw[10:] or "-" in raw[10:]:
        raise ValueError("not_local_time")
    moment = parse_iso(raw)
    if moment.tzinfo is not None:
        raise ValueError("not_local_time")
    return moment


class _Observance:
    """One STANDARD/DAYLIGHT block; supports bounded YEARLY rules and RDATEs."""

    def __init__(self, data):
        if not isinstance(data, dict) or str(data.get("type", "")).upper() not in {"STANDARD", "DAYLIGHT"}:
            raise ValueError("invalid_observance")
        self.start = _wall(data.get("dtstart"))
        self.offset_from = _offset(data.get("offset_from"))
        self.offset_to = _offset(data.get("offset_to"))
        rdates = data.get("rdate") or []
        if not isinstance(rdates, list) or len(rdates) > MAX_RDATES:
            raise ValueError("invalid_rdate")
        self.rdates = []
        for value in rdates:
            raw = str(value).strip()
            if raw.endswith("Z"):  # UTC onset -> local wall in offset_from
                moment = parse_iso(raw[:-1]) + self.offset_from
            else:
                moment = _wall(raw)
            self.rdates.append(moment)
        self.rule = None
        rule = data.get("rrule")
        if rule:
            fields = {}
            for item in str(rule).split(";"):
                key, separator, value = item.partition("=")
                key = key.upper()
                if not separator or not value or key in fields:
                    raise ValueError("invalid_rule")
                fields[key] = value.upper()
            if fields.get("FREQ") != "YEARLY" or set(fields) - {"FREQ", "BYMONTH", "BYDAY", "BYMONTHDAY", "UNTIL", "COUNT", "INTERVAL"}:
                raise ValueError("unsupported_rule")
            if fields.get("INTERVAL", "1") != "1":
                raise ValueError("unsupported_rule")
            month = int(fields.get("BYMONTH", self.start.month))
            if not 1 <= month <= 12:
                raise ValueError("invalid_rule")
            byday = None
            if "BYDAY" in fields:
                match = _BYDAY.match(fields["BYDAY"])
                if match is None:
                    raise ValueError("unsupported_rule")
                ordinal = int(match.group(1)) if match.group(1) else None
                if ordinal is not None and not (1 <= abs(ordinal) <= 5):
                    raise ValueError("invalid_rule")
                byday = (ordinal, _WEEKDAYS.index(match.group(2)))
            monthdays = None
            if "BYMONTHDAY" in fields:
                monthdays = {int(item) for item in fields["BYMONTHDAY"].split(",")}
                if not all(1 <= item <= 31 for item in monthdays):
                    raise ValueError("unsupported_rule")
            if byday is None and monthdays is None:
                monthdays = {self.start.day}
            if byday is not None and byday[0] is None and monthdays is None:
                raise ValueError("unsupported_rule")
            until = None
            if "UNTIL" in fields:
                raw = fields["UNTIL"]
                until = (parse_iso(raw[:-1]) + self.offset_from if raw.endswith("Z")
                         else parse_iso(raw))
            count = int(fields["COUNT"]) if "COUNT" in fields else None
            if count is not None and count <= 0:
                raise ValueError("invalid_rule")
            self.rule = (month, byday, monthdays, until, count)

    def _in_year(self, year):
        month, byday, monthdays, _, _ = self.rule
        days = []
        for day in range(1, 32):
            try:
                candidate = datetime(year, month, day, self.start.hour, self.start.minute, self.start.second)
            except ValueError:
                break
            if monthdays is not None and day not in monthdays:
                continue
            if byday is not None and candidate.weekday() != byday[1]:
                continue
            days.append(candidate)
        if byday is not None and byday[0] is not None:
            ordinal = byday[0]
            if monthdays is not None or abs(ordinal) > len(days):
                return []
            return [days[ordinal - 1 if ordinal > 0 else ordinal]]
        return days

    def onsets(self, year):
        """Local wall onsets (in offset_from) that fall in ``year``."""
        result = [moment for moment in self.rdates if moment.year == year]
        if self.rule is None:
            if self.start.year == year:
                result.append(self.start)
            return result
        _, _, _, until, count = self.rule
        if year < self.start.year:
            return result
        if count is not None:
            # COUNT is bounded and evaluated from the first year onward.
            produced = 0
            for current in range(self.start.year, year + 1):
                for moment in self._in_year(current):
                    if moment < self.start:
                        continue
                    produced += 1
                    if produced > count:
                        return result
                    if current == year:
                        result.append(moment)
            return result
        for moment in self._in_year(year):
            if moment >= self.start and (until is None or moment <= until):
                result.append(moment)
        return result


class CustomZone(tzinfo):
    """An exact, bounded evaluation of one in-file VTIMEZONE definition."""

    def __init__(self, tzid, observances):
        if not isinstance(observances, list) or not 1 <= len(observances) <= MAX_OBSERVANCES:
            raise ValueError("invalid_vtimezone")
        self.tzid = str(tzid)
        self._observances = [_Observance(item) for item in observances]
        self._earliest = min(self._observances, key=lambda item: item.start)
        self._cache = {}

    def __repr__(self):
        return f"CustomZone({self.tzid!r})"

    def _transitions(self, year):
        """UTC-naive onsets with offsets for years around ``year``, sorted."""
        if year not in self._cache:
            items = []
            for current in (year - 1, year, year + 1):
                for observance in self._observances:
                    for onset in observance.onsets(current):
                        items.append((onset - observance.offset_from, observance.offset_from, observance.offset_to))
            self._cache[year] = sorted(set(items))
        return self._cache[year]

    def _offset_at_utc(self, utc):
        active = None
        for onset, _, offset_to in self._transitions(utc.year):
            if onset <= utc:
                active = offset_to
        if active is None:
            # Before the first onset in the window: the previous year's last onset
            # is included above, so only times before the definition remain.
            earlier = [item for item in self._transitions(utc.year - 2) if item[0] <= utc]
            active = earlier[-1][2] if earlier else self._earliest.offset_from
        return active

    def utcoffset(self, dt):
        if dt is None:
            return None
        wall = dt.replace(tzinfo=None)
        for onset, offset_from, offset_to in self._transitions(wall.year):
            before, after = onset + offset_from, onset + offset_to
            if offset_to > offset_from and before <= wall < after:  # gap
                return offset_from if not dt.fold else offset_to
            if offset_to < offset_from and after <= wall < before:  # repeated hour
                return offset_from if not dt.fold else offset_to
        guess = self._offset_at_utc(wall - self._earliest.offset_from)
        return self._offset_at_utc(wall - guess)

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return self.tzid

    def fromutc(self, dt):
        utc = dt.replace(tzinfo=None)
        offset = self._offset_at_utc(utc)
        local = utc + offset
        candidate = local.replace(tzinfo=self)
        if candidate.utcoffset() != offset:
            candidate = candidate.replace(fold=1)
        return candidate


def calendar_timezones(annotations):
    """Build TZID -> CustomZone (or None when the definition is unusable)."""
    zones = {}
    for item in annotations or ():
        if not isinstance(item, dict) or item.get("kind") != "calendar_timezone":
            continue
        tzid = item.get("tzid")
        if not isinstance(tzid, str) or not tzid or len(tzid) > 255:
            continue
        if tzid in zones:  # duplicate definitions are ambiguous
            zones[tzid] = None
            continue
        try:
            zones[tzid] = CustomZone(tzid, item.get("observances"))
        except (ValueError, TypeError, OverflowError):
            zones[tzid] = None
    return zones


def valid_calendar_wall_time(moment):
    if not isinstance(moment.tzinfo, (ZoneInfo, CustomZone)):
        return True
    return moment.astimezone(timezone.utc).astimezone(moment.tzinfo).replace(tzinfo=None) == moment.replace(tzinfo=None)


def parse_iso(text):
    """Parse ISO 8601, including the compact iCalendar form Python 3.10 rejects."""
    compact = re.fullmatch(r"(\d{4})(\d\d)(\d\d)(?:T(\d\d)(\d\d)(\d\d)(\+00:00)?)?", text)
    if compact:
        year, month, day, hour, minute, second, offset = compact.groups()
        text = f"{year}-{month}-{day}" + (f"T{hour}:{minute}:{second}{offset or ''}" if hour else "")
    return datetime.fromisoformat(text)


def calendar_instant(value, context=None, *, custom_timezone=False, timezones=None):
    context = context if isinstance(context, dict) else {}
    value = context.get("value", value)
    if not isinstance(value, str) or not value or context.get("kind") == "date":
        return None
    try:
        moment = parse_iso(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    tzid = context.get("tzid")
    if tzid:
        if not isinstance(tzid, str) or len(tzid) > 255:
            return None
        if timezones and tzid in timezones:
            zone = timezones[tzid]
            if zone is None:
                return None
            return moment.replace(tzinfo=zone) if moment.tzinfo is None else moment.astimezone(zone)
        if custom_timezone:
            return None
        try:
            zone = ZoneInfo(tzid)
        except (ZoneInfoNotFoundError, ValueError, OSError):
            return None
        moment = moment.replace(tzinfo=zone) if moment.tzinfo is None else moment.astimezone(zone)
        return moment
    return moment if moment.tzinfo is not None else None


def _wall_surrogate(context, basis):
    """A wall value tagged UTC only as an arithmetic surrogate, never an instant."""
    if not isinstance(context, dict) or context.get("kind") != basis or context.get("tzid"):
        return None
    raw = str(context.get("value") or "").strip()
    try:
        moment = parse_iso(raw)
    except ValueError:
        return None
    if moment.tzinfo is not None:
        return None
    if basis == "date" and (moment.hour or moment.minute or moment.second or len(raw) > 10):
        return None
    return moment.replace(tzinfo=timezone.utc)


def wall_text(surrogate, basis):
    if surrogate is None:
        return None
    moment = surrogate if isinstance(surrogate, datetime) else datetime.fromisoformat(str(surrogate))
    return moment.date().isoformat() if basis == "date" else moment.replace(tzinfo=None).isoformat()


def _context_kind(context):
    return context.get("kind") if isinstance(context, dict) else None


def normalize_calendar_annotation(annotation, timezones=None):
    """Resolve a copied ledger view; retain original raw contexts in extraction storage."""
    if not isinstance(annotation, dict) or annotation.get("kind") != "calendar_event":
        return annotation
    result = dict(annotation)
    contexts = annotation.get("calendar_times")
    contexts = contexts if isinstance(contexts, dict) else {}
    custom = bool(annotation.get("calendar_has_vtimezone"))
    timezones = timezones or {}

    def first(key):
        values = contexts.get(key)
        return values[0] if isinstance(values, list) and values else None

    start_context = first("start")
    basis = "unknown"
    if calendar_instant(annotation.get("start"), start_context, custom_timezone=custom, timezones=timezones) is not None:
        basis = "instant"
    elif _context_kind(start_context) in WALL_BASES and _wall_surrogate(start_context, start_context["kind"]) is not None:
        basis = start_context["kind"]
    result["calendar_basis"] = basis

    for key in ("start", "end", "recurrence_id"):
        context = first(key)
        if basis in WALL_BASES and key != "recurrence_id":
            surrogate = _wall_surrogate(context, basis)
            result[key] = surrogate.isoformat() if surrogate is not None else None
            continue
        moment = calendar_instant(annotation.get(key), context, custom_timezone=custom, timezones=timezones)
        if key == "recurrence_id" and moment is None and _context_kind(context) in WALL_BASES:
            surrogate = _wall_surrogate(context, context["kind"])
            if surrogate is not None:
                result[key] = surrogate.isoformat()
                result["calendar_recurrence_basis"] = context["kind"]
                continue
        result[key] = moment.isoformat() if moment is not None else None
        if key == "recurrence_id" and annotation.get(key):
            result["calendar_recurrence_basis"] = "instant"
            if moment is None:
                result["calendar_unresolved_exception"] = True
        if key == "start" and moment is not None and isinstance(context, dict):
            result["calendar_tzid"] = context.get("tzid")
            tzid = context.get("tzid")
            if tzid and tzid in timezones and timezones[tzid] is not None:
                result["calendar_zone"] = timezones[tzid]
    for key in ("rdate", "exdate"):
        values = contexts.get(key)
        if not isinstance(values, list) or (not values and annotation.get(key)):
            values = [{"value": value.strip()} for value in str(annotation.get(key) or "").split(",") if value.strip()]
        moments = []
        for context in values:
            if basis in WALL_BASES:
                moment = _wall_surrogate(context, basis)
            else:
                moment = calendar_instant(None, context, custom_timezone=custom, timezones=timezones)
            if moment is None:
                result["calendar_unresolved_exception"] = True
            else:
                moments.append(moment.isoformat())
        result[key] = ",".join(moments) if moments else None
    return result


def calendar_recurrence_start(value, tzid, zone=None):
    moment = calendar_instant(value)
    if moment is None or not (tzid or zone):
        return moment
    try:
        zone = zone if zone is not None else ZoneInfo(tzid)
        wall = moment.replace(tzinfo=zone)
        return wall if wall.utcoffset() == moment.utcoffset() else moment.astimezone(zone)
    except (ZoneInfoNotFoundError, ValueError, TypeError, OSError):
        return None
