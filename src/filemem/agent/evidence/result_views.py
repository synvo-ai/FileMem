"""Short views of long perception results for the model.

The complete observations stay in storage; these views only limit what one
tool call delivers.
"""

import json


def summarize_audio(result, args):
    """Delivery only: canonical transcript/coverage remain in observation storage.

    Whole evidence units that fit are citable; omitted-unit excerpts/paths are
    navigation only. Never truncate a canonical evidence object's text.
    """
    if (not isinstance(result, dict) or result.get("mode") != "audio"
            or not isinstance(args, dict) or not args.get("source_id") or not args.get("path")
            or len(json.dumps(result, ensure_ascii=False).encode()) <= 24000):
        return result
    observations = result.get("observations") or []
    coverage = result.get("coverage") or {}
    # Detailed per-unit plans can be larger than the transcript. Keep scalar
    # counters/flags exactly, label omitted details, and never infer success.
    compact_coverage = {k: v for k, v in coverage.items()
                        if type(v) in (int, float, bool) or v is None
                        or (isinstance(v, str) and len(v) <= 200)}
    if coverage.get("omitted_pages"):
        compact_coverage["omitted_pages"] = True
    if (coverage.get("failed_units") and type(coverage.get("failed_units")) is not int
            or coverage.get("truncated") and type(coverage.get("truncated")) is not bool):
        compact_coverage["truncated"] = True
    summary = {
        "mode": "audio", "status": result.get("status"), "query": result.get("query"),
        "coverage": compact_coverage,
        "coverage_details_omitted": compact_coverage != coverage,
        "warnings": [str(w)[:300] for w in result.get("warnings", [])[:8]],
        "observation_count": len(observations), "transcript_omitted": True,
        "source_id": (args or {}).get("source_id"), "path": (args or {}).get("path"),
        "observations": [],
        "audio_progress": result.get("audio_progress"),
        "next_action": "Full transcript units remain indexed. Use search or read with this source_id/path to retrieve needed spans. Excerpts without citation bindings are navigation only; this bounded view does not establish complete transcript content.",
    }
    for observation in observations[:8]:
        if not isinstance(observation, dict):
            continue
        view = {key: observation[key] for key in ("locator", "start", "end") if key in observation}
        view["observation_excerpt"] = str(observation.get("observation") or "")[:300]
        # Include only whole canonical wire objects fitting the view budget.
        # The canonical record's own copy still counts toward unchanged quota.
        for evidence in observation.get("evidence", []):
            if len(json.dumps(evidence, ensure_ascii=False).encode()) <= 2000:
                view.setdefault("evidence", []).append(evidence)
        if not view.get("evidence"):
            view.pop("observation_excerpt", None)
        candidate = {**summary, "observations": [*summary["observations"], view]}
        if len(json.dumps(candidate, ensure_ascii=False).encode()) > 24000:
            break
        summary = candidate
    summary["observation_previews_omitted"] = max(0, len(observations) - len(summary["observations"]))
    return summary


def summarize_sparse_video(visual):
    """Return a bounded, timestamped map so the agent can select a video locus."""
    frames = visual.get("frames") if isinstance(visual, dict) else None
    frames = frames if isinstance(frames, list) else []
    audio_key = next((key for key in ("audio_transcript", "audio_vad")
                      if isinstance(visual.get(key), dict)), None)
    audio = visual.get(audio_key, {}) if audio_key else {}
    observations = audio.get("observations", [])
    observations = observations if isinstance(observations, list) else []

    def locators(items, maximum=24):
        values = []
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("locator"), str):
                values.append(item["locator"])
            if len(values) >= maximum:
                break
        return values

    coverage = visual.get("coverage") if isinstance(visual.get("coverage"), dict) else {}
    audio_coverage = audio.get("coverage") if isinstance(audio.get("coverage"), dict) else {}
    segment_map = []
    for frame in frames[:16]:
        if not isinstance(frame, dict):
            continue
        evidence = frame.get("evidence")
        evidence = evidence if isinstance(evidence, list) else []
        primary = next((item for item in evidence if isinstance(item, dict)), {})
        observation = frame.get("observation")
        if not isinstance(observation, str) or not observation:
            observation = primary.get("text", "")
        if not isinstance(observation, str):
            observation = ""
        segment_map.append({
            "locator": frame.get("locator"),
            "start": frame.get("start"),
            "end": frame.get("end"),
            "evidence_id": primary.get("evidence_id"),
            "citation": primary.get("citation"),
            # The excerpt lets the agent route by actual events in this
            # interval without paging a possibly stale result_ref. The
            # complete, registered observation remains available via read.
            "observation_excerpt": observation[:1200],
        })
    return {
        "mode": visual.get("mode", "sparse"),
        "status": visual.get("status", "unknown"),
        "query": visual.get("query"),
        "coverage": coverage,
        "warnings": list(visual.get("warnings", []))[:20],
        "frame_count": len(frames),
        "frame_locators": locators(frames),
        "segment_map": segment_map,
        "segment_map_omitted": max(0, len(frames) - len(segment_map)),
        "audio": {
            "mode": audio.get("mode", "audio"),
            "status": audio.get("status", "unknown"),
            "coverage": audio_coverage,
            "observation_count": len(observations),
            "observation_locators": locators(observations),
            "warnings": list(audio.get("warnings", []))[:20],
        },
        "next_step": (
            "Use segment_map's timestamped observation excerpts to select the 60-second "
            "interval that contains the relevant scene. For exact visual text or attributes, "
            "call caption_video_query on that exact interval; copy its start/end from the map "
            "and never choose a range from whole-video duration alone. If the target is not "
            "covered by the excerpts, read this sparse result's exact result_ref for more "
            "detail before selecting a segment. The excerpts are located evidence, not "
            "exhaustive video coverage."
        ),
    }
