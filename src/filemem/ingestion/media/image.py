"""Deterministic image probing. No model, network or decoder dependency.

Only the container header is inspected: format and pixel dimensions. Pixels are
never decoded here, so this layer is cheap and always available. Visual content
requires a separately configured vision backend (see ``vision_gateway``).
"""

from pathlib import Path
from io import BytesIO

from filemem.ingestion import TextExtraction

MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

# A generous header bound: enough for every supported container's metadata.
_HEADER_BYTES = 64 * 1024


def _png(data: bytes):
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) < 24:
        return None
    if data[12:16] != b"IHDR":
        return None
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    return width, height


def _jpeg(data: bytes):
    if not data.startswith(b"\xff\xd8"):
        return None
    index = 2
    size = len(data)
    while index + 9 < size:
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        index += 2
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > size:
            return None
        length = int.from_bytes(data[index : index + 2], "big")
        if length < 2:
            return None
        # SOF0..SOF15 except DHT(0xC4), JPG(0xC8) and DAC(0xCC) carry dimensions.
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if index + 7 > size:
                return None
            height = int.from_bytes(data[index + 3 : index + 5], "big")
            width = int.from_bytes(data[index + 5 : index + 7], "big")
            return width, height
        index += length
    return None


def _webp(data: bytes):
    if len(data) < 30 or data[0:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8 ":
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
        return width, height
    if chunk == b"VP8L" and len(data) >= 25:
        bits = int.from_bytes(data[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return width, height
    if chunk == b"VP8X" and len(data) >= 30:
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    return None


def _gif(data: bytes):
    if len(data) < 13 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    width = int.from_bytes(data[6:8], "little")
    height = int.from_bytes(data[8:10], "little")
    # A graphic control extension precedes each frame; the count is bounded by
    # the read window and is reported as an approximation, never as an exact sum.
    return width, height, max(1, data.count(b"\x21\xf9\x04"))


_PARSERS = ((_png, "png"), (_jpeg, "jpeg"), (_webp, "webp"))


def probe(data: bytes) -> dict:
    """Return the container's media type and pixel dimensions when known.

    The declared suffix is not trusted: detection is by magic bytes, so a
    mislabeled file is reported honestly or left unknown, never guessed.
    """
    header = data[:_HEADER_BYTES]
    for parser, name in _PARSERS:
        try:
            found = parser(header)
        except (IndexError, ValueError):
            found = None
        if found is not None:
            width, height = found
            return {
                "format": name,
                "media_type": MEDIA_TYPES[f".{name}"],
                "width": width,
                "height": height,
            }
    gif = _gif(data)
    if gif is not None:
        width, height, frames = gif
        return {
            "format": "gif",
            "media_type": MEDIA_TYPES[".gif"],
            "width": width,
            "height": height,
            "frames": frames,
        }
    return {"format": None, "media_type": None, "width": None, "height": None}


def oriented_input(data: bytes):
    """Present EXIF orientation explicitly; retain a map to original pixels.

    Used only by opt-in automatic region navigation. Ordinary/explicit caller
    image inspection keeps its existing presentation and coordinate contract.
    """
    from PIL import Image, ImageOps
    with Image.open(BytesIO(data)) as image:
        orientation = image.getexif().get(274, 1)
        if type(orientation) is not int or orientation not in range(1, 9):
            raise ValueError("Unsupported image orientation.")
        if getattr(image, "n_frames", 1) > 1:
            raise ValueError("Animated images do not support automatic regions.")
        source_size = list(image.size)
        presented_size = source_size[::-1] if orientation >= 5 else source_size
        transform = {"contract": "exif-oriented-pixels:v1", "source_orientation": orientation,
                     "source_size": source_size, "presented_size": presented_size,
                     "region_coordinates": "original_source_pixels_normalized"}
        if orientation == 1 and image.mode in {"RGB", "RGBA", "L"}:
            return data, transform
        presented = ImageOps.exif_transpose(image)
        presented = presented.convert("RGBA" if "A" in presented.getbands() else "RGB")
        # A fresh image prevents a decoder applying the orientation a second time.
        clean = Image.new(presented.mode, presented.size)
        clean.paste(presented)
        output = BytesIO()
        clean.save(output, format="PNG")
        return output.getvalue(), transform


def original_region(region, orientation):
    """Map a presented normalized box back to the original EXIF pixel axes."""
    if region is None:
        return None
    inverse = {
        1: lambda u, v: (u, v), 2: lambda u, v: (1-u, v),
        3: lambda u, v: (1-u, 1-v), 4: lambda u, v: (u, 1-v),
        5: lambda u, v: (v, u), 6: lambda u, v: (v, 1-u),
        7: lambda u, v: (1-v, 1-u), 8: lambda u, v: (1-v, u),
    }[orientation]
    points = [inverse(x, y) for x in (region[0], region[2]) for y in (region[1], region[3])]
    return [round(min(p[0] for p in points), 6), round(min(p[1] for p in points), 6),
            round(max(p[0] for p in points), 6), round(max(p[1] for p in points), 6)]


def crop_pixel_box(width, height, region):
    """Integer pixel box (left, top, right, bottom) that crop_region cuts."""
    left = max(0, min(width - 1, int(region[0] * width)))
    top = max(0, min(height - 1, int(region[1] * height)))
    right = min(width, max(left + 1, int(region[2] * width + 0.999999)))
    bottom = min(height, max(top + 1, int(region[3] * height + 0.999999)))
    return left, top, right, bottom


def map_crop_bbox(bbox, width, height, region):
    """Map a crop-relative normalized xyxy box to whole-image normalized xyxy."""
    left, top, right, bottom = crop_pixel_box(width, height, region)
    cw, ch = right - left, bottom - top
    return [round(min(1.0, max(0.0, (left + bbox[0] * cw) / width)), 6),
            round(min(1.0, max(0.0, (top + bbox[1] * ch) / height)), 6),
            round(min(1.0, max(0.0, (left + bbox[2] * cw) / width)), 6),
            round(min(1.0, max(0.0, (top + bbox[3] * ch) / height)), 6)]


def crop_region(data: bytes, region):
    """Return a PNG containing one normalized region of a decoded image.

    Pillow is intentionally loaded only for the on-demand crop path; ordinary
    image probing remains dependency-free.
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("Pillow is required for image regions.") from exc
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        if getattr(image, "n_frames", 1) > 1:
            raise ValueError("Animated images are not supported for region crops.")
        left, top, right, bottom = crop_pixel_box(width, height, region)
        if right <= left or bottom <= top:
            raise ValueError("Image region is empty.")
        cropped = image.crop((left, top, right, bottom))
        output = BytesIO()
        cropped.save(output, format="PNG")
    return output.getvalue()


def _field_lines(name: str, media_type: str, size_bytes: int, info: dict) -> list:
    lines = [
        f"name: {name}",
        f"media_type: {media_type}",
        f"size_bytes: {size_bytes}",
    ]
    if info.get("width") and info.get("height"):
        lines.append(f"dimensions: {info['width']}x{info['height']}")
    if info.get("format"):
        lines.append(f"format: {info['format']}")
    if info.get("frames") and info["frames"] > 1:
        lines.append(f"frames: {info['frames']} (animated; vision sees the first frame)")
    return lines


def probe_extraction(path: Path, data: bytes, *, size_bytes: int) -> TextExtraction:
    """Deterministic image layer: header facts only, no pixel decoding."""
    info = probe(data)
    media_type = info["media_type"] or "application/octet-stream"
    body = "\n".join(_field_lines(path.name, media_type, size_bytes, info))
    notice = (
        "Deterministic image probe only (format and dimensions); pixels were "
        "not read and no visual content is indexed here. Configure a vision "
        "backend to add a model-generated description."
    )
    from filemem.ingestion.media.exif import exif_capture

    capture = exif_capture(data) if media_type == "image/jpeg" else None
    return TextExtraction(
        f"[image]\n{body}",
        "builtin.image",
        "2",
        media_type,
        "extracted_line",
        ({"locator": "image", "text": body},),
        (capture,) if capture else (),
        (),
        (notice,),
    )


def caption_extraction(
    media_type: str,
    probe_body: str,
    description: str,
    blocks: tuple = (),
    *,
    model: str,
    warnings: tuple = (),
) -> TextExtraction:
    """Model-generated image layer: probe facts plus a VLM description.

    The description is a model observation, not source text. It is indexed for
    retrieval and clearly labeled; ``blocks`` are structured (e.g. MinerU)
    observations with their own native locators.
    """
    segments = [{"locator": "image", "text": probe_body}]
    if isinstance(description, str) and description.strip():
        segments.append({"locator": "caption", "text": description.strip()})
    segments.extend(
        item
        for item in blocks
        if isinstance(item, dict) and str(item.get("text", "")).strip()
    )
    text = "\n".join(
        f"[{item['locator']}]\n{item['text']}"
        for item in segments
        if str(item.get("text", "")).strip()
    )
    notice = (
        f"Image description generated by vision model {model}; it is a model "
        "observation, not source text and not an owner assertion. Visual "
        "coverage is limited to what the model was shown."
    )
    return TextExtraction(
        text,
        "builtin.vision",
        "1",
        media_type,
        "extracted_line",
        tuple(segments),
        (),
        tuple(warnings),
        (notice,),
    )
