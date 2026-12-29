"""Breadth rules for questions that compare several videos."""

import json
import re
from pathlib import Path

from filemem.agent.service import RunService
from filemem.errors import FileMemError

_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
_MAX_CANDIDATES = 64


class VideoComparison(RunService):
    """Breadth rules for questions that compare several videos.

    They apply only when a complete analyze_set result lists the videos. File
    names are navigation metadata and never count as visual evidence.
    """

    def require_screening(self, call):
        """Ask for a screen of every compared video before a close look at one."""
        candidates = self.candidates(call)
        if not candidates or not candidates - self.run.video_screened_candidates:
            return
        if len(candidates) > _MAX_CANDIDATES:
            raise FileMemError(
                "The complete comparative video boundary exceeds the screening limit. Narrow it to a defensible complete R0 boundary before video perception.",
                "video_candidate_boundary_too_large", 1,
            )
        source_id = next(iter(candidates))[0]
        raise FileMemError(
            "Before per-clip video perception, screen the entire complete comparative boundary with screen_video_candidates. Use this exact source_id and paths array; screening is navigation only, then inspect selected clips with caption_video_sparse. "
            + json.dumps({"source_id": source_id,
                          "paths": sorted(path for _sid, path in candidates)}, ensure_ascii=False),
            "video_candidate_screen_required", 1,
        )

    def require_breadth(self, call):
        """Ask for sparse maps of two compared videos before refining one."""
        if call.name not in {"caption_video_dense", "caption_video_query"}:
            return
        candidates = self.candidates(call)
        if not candidates:
            return
        args = json.loads(call.arguments)
        inspected = self.run.video_sparse_inspected & candidates
        # Without a map of the current video, the sparse-map rule applies instead.
        if len(inspected) >= 2 or (args["source_id"], args["path"]) not in inspected:
            return
        alternatives = sorted(candidates - inspected)
        if not alternatives:
            return
        raise FileMemError(
            "Before refining this clip, inspect one distinct video from the same "
            "complete candidate boundary with caption_video_sparse. This is a "
            "breadth-first comparison rule; paths are candidates, not visual evidence. "
            "Uninspected candidates: "
            + json.dumps([
                {"source_id": source_id, "path": path}
                for source_id, path in alternatives[:8]
            ], ensure_ascii=False),
            "video_candidate_breadth_required",
            1,
        )

    def candidates(self, call):
        """Return the videos that the question compares with this one, or None."""
        if call.name not in {"caption_video_sparse", "caption_video_dense", "caption_video_query"}:
            return None
        if not re.search(
            r"\b(?:compare|comparison|versus|vs\.?|same|different)\b",
            self.run.question,
            re.IGNORECASE,
        ):
            return None
        try:
            args = json.loads(call.arguments)
        except (TypeError, json.JSONDecodeError):
            return None  # The tool itself reports malformed arguments.
        if not isinstance(args, dict):
            return None
        current = (args.get("source_id"), args.get("path"))
        if not all(isinstance(value, str) for value in current):
            return None
        for receipt in reversed(self.run.coverage_receipts):
            if (receipt.get("superseded") or receipt.get("exhaustive") is not True
                    or receipt.get("next_offset") is not None):
                continue
            videos = {
                (ref[0], ref[1])
                for ref in receipt.get("member_refs", [])
                if isinstance(ref, (tuple, list)) and len(ref) == 2
                and isinstance(ref[0], str) and isinstance(ref[1], str)
                and ref[0] == current[0]
                and Path(ref[1]).suffix.casefold() in _VIDEO_SUFFIXES
            }
            if current in videos and len(videos) >= 2:
                return self._compared(videos, current)
        return None

    def _compared(self, videos, current):
        """Narrow a complete list of videos to what the question compares.

        Videos that the question names by file name or stem are the targets.
        With none named, a plural reference keeps the whole list, and any other
        question, such as a comparison inside one clip, has no breadth rule.
        """
        question = self.run.question.casefold()
        named = {
            ref for ref in videos
            if Path(ref[1]).name.casefold() in question
            or (len(Path(ref[1]).stem) >= 4 and re.search(
                rf"\b{re.escape(Path(ref[1]).stem.casefold())}\b", question))
        }
        if named:
            return named if len(named) >= 2 and current in named else None
        if re.search(
            r"\b(?:clips|videos|footage|recordings|files|commercials|ads)\b", question,
        ):
            return videos
        return None
