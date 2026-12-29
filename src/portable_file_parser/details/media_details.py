"""Human-readable probe facts; no speech or visual content is inferred."""
from fractions import Fraction


def describe_media(kind, content):
    info = content.get("format", {})
    tags = info.get("tags", {})
    lines = [f"# {tags.get('title') or kind.upper()}"]
    for key, label in (("artist", "Artist"), ("album", "Album"), ("genre", "Genre tag"), ("date", "Date"), ("creation_time", "Recorded metadata time"), ("comment", "Comment"), ("description", "Description"), ("location", "Location tag")):
        if tags.get(key):
            lines.append(f"- {label}: {tags[key]}")
    for key, label, unit in (("duration", "Duration", "s"), ("bit_rate", "Bit rate", "bit/s"), ("size", "Size", "bytes"), ("start_time", "Start", "s")):
        if info.get(key) is not None:
            lines.append(f"- {label}: {info[key]} {unit}")
    for stream in content.get("streams", []):
        kind = stream.get("codec_type", "unknown")
        parts = [stream.get("codec_long_name") or stream.get("codec_name", "unknown codec")]
        if kind == "video":
            parts.append(f"{stream.get('width', '?')} × {stream.get('height', '?')}")
            rate = stream.get("avg_frame_rate")
            try:
                fps = float(Fraction(rate))
                if fps > 0:
                    parts.append(f"{fps:g} fps (average)")
            except (TypeError, ValueError, ZeroDivisionError):
                pass
            for key in ("pix_fmt", "color_space", "color_transfer", "color_primaries"):
                if stream.get(key):
                    parts.append(f"{key}: {stream[key]}")
            for side in stream.get("side_data_list", []):
                if "rotation" in side:
                    parts.append(f"rotation: {side['rotation']}°")
        if kind == "audio":
            if stream.get("sample_rate"):
                parts.append(f"{stream['sample_rate']} Hz")
            parts.append(stream.get("channel_layout") or f"{stream.get('channels', '?')} channels")
        stream_tags = stream.get("tags", {})
        for key in ("language", "title"):
            if stream_tags.get(key):
                parts.append(f"{key}: {stream_tags[key]}")
        flags = [name for name, value in stream.get("disposition", {}).items() if value]
        if flags:
            parts.append(", ".join(flags))
        lines.append(f"- {kind.title()} track {stream.get('index', '?')}: " + "; ".join(str(part) for part in parts))
    for chapter in content.get("chapters", []):
        lines.append(f"- Chapter {chapter.get('id', '?')}: {chapter.get('start_time', '?')}–{chapter.get('end_time', '?')} s — {chapter.get('tags', {}).get('title', '')}")
    return "\n".join(lines)
