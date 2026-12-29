"""Zero-model image catalog fingerprint, loaded before the worker is restricted.

Computes a declared 64-bit difference hash (dHash) of the EXIF-presented first
frame and reads explicit EXIF GPS coordinates. Perceptual similarity is a
pixel-layout relation only, never semantic object identity. Nothing is
downloaded, geocoded or inferred: absent/invalid GPS stays unknown.
"""
import io
import math
import re
from datetime import datetime

ALGORITHM = "dhash64-exif-oriented-first-frame:v1"
MAX_PIXELS = 64_000_000
GPS_IFD = 0x8825
EXIF_IFD = 0x8769
# Warm the lazily imported strptime module before seccomp denies file opens.
datetime.strptime("2000:01:01 00:00:00", "%Y:%m:%d %H:%M:%S")


def dhash64(image, ImageOps, Image):
    presented = ImageOps.exif_transpose(image)
    gray = presented.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    value = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            value = (value << 1) | int(left < right)
    return f"{value:016x}"


def _rational(value):
    if isinstance(value, tuple) and len(value) == 2:
        numerator, denominator = value
        if not denominator:
            raise ValueError("gps_zero_denominator")
        return float(numerator) / float(denominator)
    return float(value)


def _degrees(values, reference, positive, negative, bound):
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        return None
    if reference not in (positive, negative):
        return None
    degrees, minutes, seconds = (_rational(part) for part in values)
    if not all(math.isfinite(x) for x in (degrees, minutes, seconds)):
        return None
    if degrees < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        return None
    result = degrees + minutes / 60 + seconds / 3600
    result = -result if reference == negative else result
    return result if -bound <= result <= bound else None


def exif_gps(image):
    """Return explicit EXIF GPS latitude/longitude, or ``None`` when unknown."""
    try:
        gps = image.getexif().get_ifd(GPS_IFD)
    except Exception:
        return None
    if not gps:
        return None
    def ref(tag):
        value = gps.get(tag)
        if isinstance(value, bytes):
            value = value.decode("ascii", "ignore")
        return value.strip().upper() if isinstance(value, str) else None
    try:
        latitude = _degrees(gps.get(2), ref(1), "N", "S", 90)
        longitude = _degrees(gps.get(4), ref(3), "E", "W", 180)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if latitude is None or longitude is None:
        return None
    return {"latitude": latitude, "longitude": longitude}


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("ascii", "ignore")
    return value.strip("\x00 ") if isinstance(value, str) else None


def exif_original_time(image):
    """Return explicit EXIF DateTimeOriginal and its offset, or ``None``.

    The local clock value is never given a guessed zone: ``offset`` is ``None``
    unless OffsetTimeOriginal is present and well formed.
    """
    try:
        exif = image.getexif().get_ifd(EXIF_IFD)
    except Exception:
        return None
    raw = _text(exif.get(36867)) if exif else None
    if not raw:
        return None
    try:
        local = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if not 1800 <= local.year <= 2200:
        return None
    offset = _text(exif.get(36881))
    match = re.fullmatch(r"([+-])(\d{2}):(\d{2})", offset or "")
    if not match or int(match[2]) > 14 or int(match[3]) > 59:
        offset = None
    return {"local": local.isoformat(), "offset": offset}


def fingerprint(data, Image, ImageOps):
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    with Image.open(io.BytesIO(data)) as image:
        image_format = image.format
        if image_format not in {"PNG", "JPEG", "GIF", "WEBP"}:
            raise ValueError("unsupported_image_format")
        width, height = image.size
        if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
            raise ValueError("image_pixel_limit")
        gps = exif_gps(image)
        original = exif_original_time(image)
        image.seek(0)
        if image_format == "JPEG":
            image.draft("RGB", (max(64, width // 8), max(64, height // 8)))
        image.load()
        phash = dhash64(image, ImageOps, Image)
    return {"format": image_format.lower(), "width": width, "height": height,
            "phash": phash, "algorithm": ALGORITHM, "gps": gps,
            "original_time": original}
