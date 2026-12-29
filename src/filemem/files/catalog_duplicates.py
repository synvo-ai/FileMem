"""Pure exact/near duplicate relations over caller-authorized catalog rows.

Exact groups share the full raw-byte SHA-1 recorded by the catalog digest
policy. Near groups are connected components of declared perceptual hashes
within a fixed Hamming radius. Perceptual similarity is a pixel-layout
relation, never semantic object identity, and every relation covers only the
rows supplied (not a whole-filesystem certificate). No I/O happens here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

DIGEST_ALGORITHM = "sha1"
PHASH_ALGORITHM = "dhash64-exif-oriented-first-frame:v1"
NEAR_MAX_HAMMING = 6
_BANDS = ((0, 9), (9, 18), (18, 27), (27, 36), (36, 45), (45, 54), (54, 64))
_SHA1 = re.compile(r"[0-9a-f]{40}")
_PHASH = re.compile(r"[0-9a-f]{16}")


def _digest(metadata: dict[str, Any]) -> str | None:
    provenance = metadata.get("sha1_provenance")
    value = metadata.get("sha1")
    if (isinstance(provenance, dict) and provenance.get("status") == "measured"
            and provenance.get("algorithm") == DIGEST_ALGORITHM
            and isinstance(value, str) and _SHA1.fullmatch(value)):
        return value
    return None


def _phash(metadata: dict[str, Any]) -> int | None:
    provenance = metadata.get("phash_provenance")
    value = metadata.get("phash")
    if (isinstance(provenance, dict) and provenance.get("status") == "measured"
            and provenance.get("algorithm") == PHASH_ALGORITHM
            and isinstance(value, str) and _PHASH.fullmatch(value)):
        return int(value, 16)
    return None


def group_duplicates(rows: Iterable[tuple[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Return per-row duplicate fields keyed by row id, independent of order."""
    items = list(rows)
    ids = [row_id for row_id, _ in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate catalog row id")
    by_digest: dict[str, list[str]] = {}
    hashes: dict[str, int] = {}
    for row_id, metadata in items:
        if (value := _digest(metadata)) is not None:
            by_digest.setdefault(value, []).append(row_id)
        if (value := _phash(metadata)) is not None:
            hashes[row_id] = value
    parent = {row_id: row_id for row_id in hashes}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    # Pigeonhole: with 7 disjoint bands, distance <= 6 shares at least one band.
    seen_pairs: set[tuple[str, str]] = set()
    for low, high in _BANDS:
        mask = (1 << (high - low)) - 1
        buckets: dict[int, list[str]] = {}
        for row_id, value in hashes.items():
            buckets.setdefault((value >> low) & mask, []).append(row_id)
        for members in buckets.values():
            for i, left in enumerate(members):
                for right in members[i + 1:]:
                    pair = (left, right) if left < right else (right, left)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    if (hashes[left] ^ hashes[right]).bit_count() <= NEAR_MAX_HAMMING:
                        a, b = find(left), find(right)
                        if a != b:
                            parent[max(a, b)] = min(a, b)
    components: dict[str, list[str]] = {}
    for row_id in hashes:
        components.setdefault(find(row_id), []).append(row_id)
    result: dict[str, dict[str, Any]] = {}
    for row_id, metadata in items:
        digest = _digest(metadata)
        if digest is None:
            exact = {"dup_group": None, "dup_status": "unknown"}
        elif len(by_digest[digest]) > 1:
            exact = {"dup_group": f"sha1:{digest}", "dup_status": "exact_duplicate"}
        else:
            exact = {"dup_group": None, "dup_status": "no_exact_duplicate_in_rows"}
        if row_id not in hashes:
            near = {"near_dup_group": None, "near_dup_status": "unknown"}
        else:
            members = components[find(row_id)]
            if len(members) > 1:
                label = min(f"{hashes[m]:016x}" for m in members)
                near = {"near_dup_group": f"phash:{label}", "near_dup_status": "near_duplicate"}
            else:
                near = {"near_dup_group": None, "near_dup_status": "no_near_duplicate_in_rows"}
        result[row_id] = {**exact, **near}
    return result


BASIS = {
    "exact": "identical full raw-byte SHA-1 among supplied live-valid catalog rows",
    "near": (f"connected components of {PHASH_ALGORITHM} within Hamming distance "
             f"{NEAR_MAX_HAMMING}; perceptual similarity is not semantic object identity"),
    "complete_inventory": False,
}
