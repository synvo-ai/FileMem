"""Whether tool calls still bring something new."""

from pathlib import Path

from filemem.agent.service import RunService

READ_ACTIONS = {
    "read", "read_document", "read_documents", "read_file", "grep", "read_evidence",
}
_INSPECTION_ACTIONS = READ_ACTIONS | {
    "inspect_image", "inspect_video", "watch_video", "parse_document", "transcribe_audio",
    "caption_video_sparse", "caption_video_dense", "caption_video_query",
}
_SPEECH_PRODUCERS = {"builtin.asr.portable", "builtin.asr.portable.video"}


def _unit_counts(value):
    """Return (processed, expected) units of a result, or None."""
    coverage = value.get("coverage") if isinstance(value, dict) else None
    if not isinstance(coverage, dict):
        return None
    counts = coverage.get("processed_units"), coverage.get("expected_units")
    return counts if all(type(count) is int for count in counts) else None


class ResultProgress(RunService):
    """Whether tool calls still bring something new.

    Repeating a call is limited. The limit starts again when the repeated call
    advanced its stored coverage, for example by reading the next pages.
    """

    def note_empty_grep(self, result, args):
        """Record that one whole file does not contain a pattern.

        Only a complete scan of exactly that file counts, and it says nothing
        about other files.
        """
        if not isinstance(args, dict) or not isinstance(result, dict):
            return
        source_id, path, pattern = args.get("source_id"), args.get("path"), args.get("pattern")
        is_complete = (
            result.get("source_id") == source_id
            and result.get("files_scanned") == 1
            and result.get("indexed_files_scanned") == 1
            and result.get("skipped_files") == 0
            and result.get("scan_complete") is True
            and result.get("truncated") is False
            and result.get("offset") == 0
            and result.get("next_offset") is None
        )
        if (is_complete and result.get("matches") == [] and pattern
                and all(isinstance(value, str) for value in (source_id, path, pattern))):
            self.run.scoped_grep_receipts.append(
                {"source_id": source_id, "path": path, "pattern": pattern})

    def note_document(self, result):
        """Allow another call for the same document while its coverage grows."""
        call = self.run._last_tool_fingerprint
        if call is None or not isinstance(result, dict):
            return
        parts = {key: result.get(key) for key in ("r2_observations", "r2_visual_observations")}
        if result.get("mode") == "document":
            parts["document"] = result
        counts = {key: _unit_counts(part) for key, part in parts.items()}
        counts = {key: count for key, count in counts.items() if count is not None}
        previous = self.run._tool_progress_by_fingerprint.get(call, {})
        if any(count[0] > previous.get(key, (0, 0))[0] for key, count in counts.items()):
            self.run._same_tool_streak = 0
        if counts:
            self.run._tool_progress_by_fingerprint[call] = counts

    def note_transcript(self, result, source_id, resolved):
        """Add how many stored transcript units this call produced.

        It counts stored units, not numbers reported by the producer or model.
        """
        call = self.run._last_tool_fingerprint
        if call is None:
            return result
        units = sum(
            item.source_id == source_id and Path(item.path) == Path(resolved)
            and self.run.observation_extractors.get(item.id) in _SPEECH_PRODUCERS
            and self.run.observation_query_hashes.get(item.id) is None
            for item in self.run.observations.values()
        )
        previous = self.run._tool_progress_by_fingerprint.get(call, {}).get("audio", (0, 0))[0]
        if units > previous:
            self.run._same_tool_streak = 0
        self.run._tool_progress_by_fingerprint[call] = {"audio": (max(previous, units), 0)}
        progress = {"canonical_units": units, "new_units": max(0, units - previous)}
        self.run.trace.append({"event": "audio_result_progress", **progress})
        return {**result, "audio_progress": progress}

    def _streak_after(self, ids):
        if ids - self.run._read_delivered_evidence_ids:
            return 0
        return self.run._read_no_new_evidence_streak + 1

    def describe_read(self, ids):
        """Tell the model whether this read added source units."""
        new, streak = len(ids - self.run._read_delivered_evidence_ids), self._streak_after(ids)
        progress = {
            "new_source_units": new,
            "previously_read_source_units": len(ids) - new,
            "consecutive_reads_without_new_source_units": streak,
        }
        if streak >= 2:
            progress["guidance"] = (
                "These content reads added no new source units. Reuse the "
                "cited evidence already read, choose a different source or "
                "representation for a specific unresolved part, or state "
                "the remaining gap. Changing only the read question does "
                "not establish new coverage."
            )
        return progress

    def note_read(self, ids):
        self.run._read_no_new_evidence_streak = self._streak_after(ids)
        self.run._read_delivered_evidence_ids.update(ids)

    def note_recovery(self, name, content_ids):
        """Allow more text searches once a suggested file was really inspected.

        Its content can name a subject that the question did not.
        """
        if not self.run.media_recovery_surfaced or name not in _INSPECTION_ACTIONS:
            return
        inspected = {
            evidence_id for earlier in self.run.results.values()
            if earlier["tool"] in _INSPECTION_ACTIONS
            for evidence_id in earlier.get("evidence_ids", [])
        }
        if content_ids - inspected:
            self.run.media_recovery_surfaced = False
            self.run.media_recovery_replayed = False
            self.run.facade_text_search_count = 0
