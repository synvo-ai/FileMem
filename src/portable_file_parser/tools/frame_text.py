"""Literal per-frame caption spans; batch prose is not evidence at every time."""
from __future__ import annotations

import math
import re


_MARKER = re.compile(r"^\s*FRAME\s+([0-9]+(?:\.[0-9]+)?)\s*s?\s*:\s*", re.M)
_ANY_MARKER = re.compile(r"^\s*FRAME\b[^\n]*:", re.M)
_CHANGES = re.compile(r"^\s*CHANGES\s*:", re.M)


def frame_timestamp_labels(timestamps):
    """Use concise wire labels when all decoded timestamps stay distinct."""
    labels = [f"{time:.6f}".rstrip("0").rstrip(".") for time in timestamps]
    if len(set(labels)) != len(labels):
        return [str(time) for time in timestamps]
    return [label if "." in label else label + ".0" for label in labels]


def merge_frame_captions(captions):
    """Keep independently validated batch summaries outside the frame entries."""
    entries, summaries = [], []
    for caption in captions:
        marker = _CHANGES.search(caption)
        if marker is None:
            entries.append(caption.strip())
        else:
            entries.append(caption[:marker.start()].strip())
            summary = caption[marker.end():].strip()
            if summary:
                summaries.append(summary)
    if summaries:
        entries.append("CHANGES: " + "\n".join(summaries))
    return "\n\n".join(entries)


def frame_text(text, timestamps, target, *, require_markers=False):
    """Return a literal entry only for one supplied, uniquely labelled frame.

    A single-frame legacy caption needs no separator unless require_markers.
    A multi-frame response must identify every supplied frame exactly once and
    in supplied order.
    Unlabelled summaries, duplicate/foreign times and empty entries stay unknown.
    """
    if not isinstance(text, str) or not text.strip() or not isinstance(timestamps, (list, tuple)):
        return None
    if (type(target) not in (int, float) or not math.isfinite(target)
            or not 1 <= len(timestamps) <= 128
            or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in timestamps)):
        return None
    if any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        return None
    matches = list(_MARKER.finditer(text))
    if len(matches) != len(_ANY_MARKER.findall(text)):
        return None
    if not matches:
        if (not require_markers and len(timestamps) == 1
                and math.isclose(target, timestamps[0], rel_tol=0, abs_tol=1e-8)):
            return text
        return None
    markers = [float(marker[1]) for marker in matches]
    if len(markers) != len(timestamps) or any(a >= b for a, b in zip(markers, markers[1:])):
        return None
    if any(
        value != float(display) and not math.isclose(value, timestamp, rel_tol=0, abs_tol=1e-8)
        for value, display, timestamp in zip(markers, frame_timestamp_labels(timestamps), timestamps)
    ):
        return None
    changes = list(_CHANGES.finditer(text))
    if len(changes) > 1 or (changes and changes[0].start() < matches[-1].end()):
        return None
    selected = None
    for index, (marker, timestamp) in enumerate(zip(matches, timestamps)):
        end = matches[index + 1].start() if index + 1 < len(matches) else (
            changes[0].start() if changes else len(text))
        entry = text[marker.end():end].strip()
        if not entry:
            return None
        if math.isclose(timestamp, target, rel_tol=0, abs_tol=1e-8):
            selected = entry
    return selected
