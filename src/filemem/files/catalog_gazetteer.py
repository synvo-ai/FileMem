"""Offline nearest-place lookup over an operator-supplied GeoNames-format file.

The file is the only lookup source: nothing is downloaded, no model or network
is used, and nothing is bundled.  A place is derived only for coordinates the
catalog already holds, only for populated-place rows (feature class ``P``) and
only within a fixed radius; the result is a derived, non-authoritative label
carrying the gazetteer digest, never a source assertion about the file.
"""

from __future__ import annotations

import bisect
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

RADIUS_KM = 50.0
MAX_BYTES = 64 * 1024 * 1024
MAX_ROWS = 1_000_000
EARTH_KM = 6371.0088
_KM_PER_DEGREE = math.pi * EARTH_KM / 180.0


@dataclass(frozen=True)
class Gazetteer:
    sha256: str
    rows: int
    skipped: int
    _latitudes: tuple
    _places: tuple  # (lat, lon, geonameid, name, country) sorted by (lat, geonameid)


def load_gazetteer(path) -> Gazetteer:
    """Parse a GeoNames ``cities``-style tab file; raises OSError/ValueError if unusable."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("gazetteer file exceeds the size limit")
    data = path.read_bytes()
    places, skipped = [], 0
    for raw in data.decode("utf-8", errors="replace").splitlines():
        if not raw.strip():
            continue
        cols = raw.split("\t")
        try:
            if len(cols) < 9:
                raise ValueError
            lat, lon = float(cols[4]), float(cols[5])
            if not (math.isfinite(lat) and math.isfinite(lon)
                    and -90 <= lat <= 90 and -180 <= lon <= 180 and cols[0].strip() and cols[1].strip()):
                raise ValueError
        except ValueError:
            skipped += 1
            continue
        if cols[6] != "P":  # only populated places; other feature classes are not towns
            continue
        places.append((lat, lon, cols[0].strip(), cols[1].strip(), cols[8].strip()))
        if len(places) >= MAX_ROWS:
            break
    places.sort(key=lambda item: (item[0], item[2]))
    return Gazetteer(hashlib.sha256(data).hexdigest(), len(places), skipped,
                     tuple(item[0] for item in places), tuple(places))


def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(a)))


def nearest_place(gazetteer: Gazetteer, latitude: float, longitude: float):
    """Nearest populated place within RADIUS_KM, ties broken by geonameid; else None."""
    margin = RADIUS_KM / _KM_PER_DEGREE
    low = bisect.bisect_left(gazetteer._latitudes, latitude - margin)
    high = bisect.bisect_right(gazetteer._latitudes, latitude + margin)
    best = None
    for lat, lon, geonameid, name, country in gazetteer._places[low:high]:
        distance = _haversine_km(latitude, longitude, lat, lon)
        if distance <= RADIUS_KM and (best is None or (distance, geonameid) < (best[0], best[1])):
            best = (distance, geonameid, name, country)
    if best is None:
        return None
    return {"distance_km": best[0], "geonameid": best[1], "name": best[2], "country": best[3]}
