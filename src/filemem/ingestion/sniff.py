"""Content magic-byte detection; the declared suffix is not trusted.

Only a small bounded header is inspected. Detection routes a file whose
extension is wrong or absent to the correct extractor and records an honest
detected type. It never reads a body, decodes media or executes data.
"""

# Enough for every supported container's leading signature.
HEAD_BYTES = 512


def sniff(header: bytes):
    """Return the canonical suffix of a recognized container, else ``None``."""
    if not header:
        return None
    if header.startswith(b"%PDF"):
        return ".pdf"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if header.startswith(b"GIF87a") or header.startswith(b"GIF89a"):
        return ".gif"
    if len(header) >= 12 and header[0:4] == b"RIFF":
        form = header[8:12]
        if form == b"WEBP":
            return ".webp"
        if form == b"WAVE":
            return ".wav"
        return None
    if len(header) >= 12 and header[4:8] == b"ftyp":
        return ".mov" if header[8:12] == b"qt  " else ".mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        # EBML: WebM and Matroska share the signature; both route to video.
        return ".webm"
    if header.startswith(b"ID3"):
        return ".mp3"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return ".mp3"
    if header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        return ".zip"
    return None
