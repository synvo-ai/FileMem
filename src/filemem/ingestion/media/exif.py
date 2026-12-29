"""Bounded, dependency-free EXIF capture metadata from JPEG APP1 segments.

Only header bytes are parsed: no pixels are decoded and no external library or
model is involved. Malformed or out-of-bounds structures yield no annotation.
"""
import struct

_MAX_SCAN = 256 * 1024
_MAX_ENTRIES = 512
_DATETIME, _EXIF_IFD, _GPS_IFD = 0x0132, 0x8769, 0x8825
_ORIGINAL, _DIGITIZED, _OFFSET_ORIGINAL, _OFFSET = 0x9003, 0x9004, 0x9011, 0x9010


def _app1(data):
    if not data.startswith(b"\xff\xd8"):
        return None
    offset = 2
    limit = min(len(data), _MAX_SCAN)
    while offset + 4 <= limit:
        if data[offset] != 0xFF:
            return None
        marker = data[offset + 1]
        if marker in (0xD9, 0xDA):  # end of image / start of scan
            return None
        length = struct.unpack(">H", data[offset + 2:offset + 4])[0]
        if length < 2 or offset + 2 + length > len(data):
            return None
        body = data[offset + 4:offset + 2 + length]
        if marker == 0xE1 and body.startswith(b"Exif\x00\x00"):
            return body[6:]
        offset += 2 + length
    return None


class _Tiff:
    def __init__(self, data):
        if data[:2] == b"II":
            self.order = "<"
        elif data[:2] == b"MM":
            self.order = ">"
        else:
            raise ValueError("tiff_order")
        if self._unpack("H", data, 2) != 42:
            raise ValueError("tiff_magic")
        self.data = data

    def _unpack(self, kind, data, offset):
        size = struct.calcsize(kind)
        if offset < 0 or offset + size > len(data):
            raise ValueError("tiff_bounds")
        return struct.unpack(self.order + kind, data[offset:offset + size])[0]

    def ifd(self, offset):
        count = self._unpack("H", self.data, offset)
        if count > _MAX_ENTRIES:
            raise ValueError("tiff_entries")
        entries = {}
        for index in range(count):
            base = offset + 2 + 12 * index
            tag = self._unpack("H", self.data, base)
            kind = self._unpack("H", self.data, base + 2)
            number = self._unpack("I", self.data, base + 4)
            entries[tag] = (kind, number, base + 8)
        return entries

    def value(self, entry):
        kind, number, field = entry
        sizes = {2: 1, 3: 2, 4: 4, 5: 8}
        if kind not in sizes or number > 4096:
            return None
        total = sizes[kind] * number
        start = field if total <= 4 else self._unpack("I", self.data, field)
        if start + total > len(self.data):
            raise ValueError("tiff_bounds")
        if kind == 2:
            return self.data[start:start + total].split(b"\x00", 1)[0].decode("ascii", "replace").strip()
        if kind in (3, 4):
            code = "H" if kind == 3 else "I"
            return [self._unpack(code, self.data, start + sizes[kind] * i) for i in range(number)]
        return [(self._unpack("I", self.data, start + 8 * i), self._unpack("I", self.data, start + 8 * i + 4))
                for i in range(number)]


def _degrees(values, reference):
    if not isinstance(values, list) or len(values) != 3 or any(den == 0 for _, den in values):
        return None
    result = sum((num / den) / factor for (num, den), factor in zip(values, (1, 60, 3600)))
    return -result if reference in ("S", "W") else result


def exif_capture(data):
    """Return a ``media_captured`` annotation dict, or None."""
    try:
        payload = _app1(data)
        if payload is None:
            return None
        tiff = _Tiff(payload)
        root = tiff.ifd(tiff._unpack("I", payload, 4))
        exif = tiff.ifd(tiff.value(root[_EXIF_IFD])[0]) if _EXIF_IFD in root else {}
        captured, offset, field = None, None, None
        for tag, offset_tag, name in ((_ORIGINAL, _OFFSET_ORIGINAL, "DateTimeOriginal"),
                                       (_DIGITIZED, None, "DateTimeDigitized")):
            if tag in exif:
                captured, field = tiff.value(exif[tag]), name
                if offset_tag in exif:
                    offset = tiff.value(exif[offset_tag])
                break
        if captured is None and _DATETIME in root:
            # File-change time, not capture time; a fallback consistent with the
            # portable parser, recorded as such in ``field``.
            captured, field = tiff.value(root[_DATETIME]), "DateTime"
            offset = tiff.value(exif[_OFFSET]) if _OFFSET in exif else None
        if not isinstance(captured, str) or not captured:
            return None
        latitude = longitude = None
        if _GPS_IFD in root:
            gps = tiff.ifd(tiff.value(root[_GPS_IFD])[0])
            if all(tag in gps for tag in (1, 2, 3, 4)):
                latitude = _degrees(tiff.value(gps[2]), tiff.value(gps[1]))
                longitude = _degrees(tiff.value(gps[4]), tiff.value(gps[3]))
    except (ValueError, struct.error, IndexError, TypeError, KeyError):
        return None
    place = f"{latitude}, {longitude}" if latitude is not None and longitude is not None else None
    return {
        "kind": "media_captured", "date": captured,
        "offset": offset if isinstance(offset, str) and offset else None,
        "field": field, "place": place, "latitude": latitude, "longitude": longitude,
        "locator": "image:metadata", "fidelity": "R0", "producer": "builtin.image.exif",
    }
