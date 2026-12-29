"""Video probing, frame inspection and video memory."""

import hashlib
import json
import math
import re
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from filemem.agent.observations.producer_fingerprint import processing_fingerprint
from filemem.errors import FileMemError
from filemem.harness.contracts import VIDEO_MEMORY_CURSOR_PATTERN
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion import VIDEO_SUFFIXES
from filemem.ingestion.media import video as video_media
from filemem.prompts import content as prompt_content, load as prompt_load
from filemem.core.security import media_signature_from_fd, open_source
from filemem.app.limits import (
    MAX_VIDEO_MEMORY_SCAN_NODES,
    MAX_VIDEO_OBSERVATIONS,
)
from filemem.app.support import digest


class VideoUseCases:
    """Video probing, frame inspection and video memory."""

    def probe_video_duration(self, source_id: str, path: str):
        """Read one permitted video's container duration without decoding frames."""
        source = self._source(source_id)
        scoped = self._scoped_paths(source, [path])
        if not scoped or len(scoped) != 1:
            raise FileMemError(
                "Video duration probe requires one source-relative path.",
                "invalid_tool",
                2,
            )
        target = scoped[0]
        if target.suffix.lower() not in VIDEO_SUFFIXES:
            raise FileMemError(
                "Video duration probe requires a supported video path.",
                "invalid_tool",
                2,
            )
        try:
            info = safe_stat(target)
        except OSError as exc:
            raise FileMemError("Video is unavailable.", "invalid_tool", 2) from exc
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise FileMemError(
                "Video duration probe requires a regular, non-linked file.",
                "permission_denied",
                4,
            )
        with self.lock:
            if not self._allowed(target, source):
                raise FileMemError("Video access was revoked.", "permission_denied", 4)
            settings = self.store.settings()
            probe = video_media.ffprobe_path(
                settings.get("ingestion.video.ffmpeg_path", "")
            )
        if probe is None:
            return None
        with open_source(target) as (fd, media):
            if identity(media) != identity(info):
                raise FileMemError("Video source changed before probing.", "state_changed", 4)
            signature = media_signature_from_fd(fd, media)

            def check():
                with self.lock:
                    current_source = self._source(source_id)
                    if not self._allowed(target, current_source):
                        raise FileMemError("Video access was revoked.", "permission_denied", 4)
                    if identity(safe_stat(target)) != identity(info):
                        raise FileMemError("Video source changed while probing.", "state_changed", 4)

            check()
            duration = video_media.probe_duration(probe, fd, check)
            check()
            if media_signature_from_fd(fd, media) != signature:
                raise FileMemError("Video source changed while probing.", "state_changed", 4)
        return duration

    def scan_video_keyframes(self, source_id: str, path: str = ".", limit: int = 8):
        """Return a bounded keyframe timestamp map without sending media to a model."""
        if type(limit) is not int or not 1 <= limit <= video_media.MAX_KEYFRAME_POINTS:
            raise FileMemError(
                f"Video keyframe limit must be 1–{video_media.MAX_KEYFRAME_POINTS}.",
                "invalid_tool",
                2,
            )
        source = self._source(source_id)
        scoped = self._scoped_paths(source, [path])
        if not scoped or len(scoped) != 1:
            raise FileMemError(
                "Video keyframe scan requires one source-relative video path.",
                "invalid_tool",
                2,
            )
        target = scoped[0]
        if target.suffix.lower() not in VIDEO_SUFFIXES:
            raise FileMemError("Video keyframe scan requires a supported video path.", "invalid_tool", 2)
        try:
            info = safe_stat(target)
        except OSError as exc:
            raise FileMemError("Video is unavailable.", "invalid_tool", 2) from exc
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise FileMemError(
                "Video keyframe scan requires a single regular, non-linked file.",
                "invalid_tool",
                2,
            )
        with self.lock:
            settings = self.store.settings()
            decoder = video_media.decoder_path(settings.get("ingestion.video.ffmpeg_path", ""))
        probe = video_media.ffprobe_path(settings.get("ingestion.video.ffmpeg_path", ""))
        if decoder is None or probe is None:
            raise FileMemError(
                "No ffmpeg/ffprobe decoder is available for keyframe discovery.",
                "parser_video_decoder",
                1,
            )
        with open_source(target) as (fd, media):
            version = media_signature_from_fd(fd, media)

            def check():
                with self.lock:
                    if not self._allowed(target, self._source(source_id)):
                        raise FileMemError("Video access was revoked.", "permission_denied", 4)

            times = video_media.keyframe_times(probe, fd, check, limit=limit)
        try:
            relative = target.relative_to(Path(source["root"])).as_posix()
        except ValueError:
            relative = str(target)
        return {
            "source_id": source_id,
            "path": relative,
            "source_version": version,
            "times": times,
            "requested_limit": limit,
            "coverage": (
                "Bounded ffprobe keyframe timestamp discovery; no pixels were decoded "
                "or sent to a model. Returned timestamps are seek candidates, not a "
                "scene-complete index and not proof of events, ordering or absence."
            ),
        }

    def inspect_video(
        self,
        source_id: str,
        path: str = ".",
        question: str | None = None,
        times=None,
        start=None,
        end=None,
        count: int = 4,
        fps=None,
    ):
        """Bounded video frame inspection for one permitted video file.

        Extracts up to a few small JPEG frames at requested (or evenly sampled)
        timestamps with an external decoder, sends each to the configured vision
        backend, and returns model observations with native ``video:{t}s``
        locators. It sends no whole video, returns no raw frames as citations,
        rechecks access/identity around the batch, and never auto-retries: a
        re-run may duplicate provider charges.
        """
        if question is not None and (
            not isinstance(question, str)
            or len(question) > 2000
            or "\x00" in question
        ):
            raise FileMemError(
                "Video question must be a short single-line string.",
                "invalid_tool",
                2,
            )
        if type(count) is not int or not 1 <= count <= video_media.MAX_FRAMES:
            raise FileMemError(
                f"Video frame count must be 1\u2013{video_media.MAX_FRAMES}.",
                "invalid_tool",
                2,
            )
        if fps is not None and (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise FileMemError(
                "Video frame rate must be a positive number of frames per second.",
                "invalid_tool",
                2,
            )
        selected_times = None
        if times is not None:
            if fps is not None:
                raise FileMemError(
                    "Provide either explicit frame times or a frame rate, not both.",
                    "invalid_tool",
                    2,
                )
            if (
                not isinstance(times, list)
                or not 1 <= len(times) <= video_media.MAX_FRAMES
            ):
                raise FileMemError(
                    f"Provide 1\u2013{video_media.MAX_FRAMES} frame times in seconds.",
                    "invalid_tool",
                    2,
                )
            selected_times = []
            for value in times:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                    or value > video_media.MAX_VIDEO_SECONDS
                ):
                    raise FileMemError(
                        "Each video frame time must be a number of seconds in range.",
                        "invalid_tool",
                        2,
                    )
                selected_times.append(float(value))
        elif start is not None or end is not None:
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, (int, float))
                or not isinstance(end, (int, float))
                or not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end <= start
                or end > video_media.MAX_VIDEO_SECONDS
            ):
                raise FileMemError(
                    "Video range needs numeric start < end in seconds.",
                    "invalid_tool",
                    2,
                )
            if count == 1:
                selected_times = [float(start)]
            else:
                duration = float(end) - float(start)
                if fps is not None:
                    rate = min(
                        video_media.MAX_FRAME_RATE,
                        max(video_media.MIN_FRAME_RATE, float(fps)),
                    )
                    sampled = max(1, math.ceil(duration * rate))
                else:
                    sampled = count
                # Never sample denser than the upper bound; compute stays bounded.
                sampled = min(
                    sampled, max(1, math.ceil(duration * video_media.MAX_FRAME_RATE))
                )
                sampled = max(1, min(sampled, video_media.MAX_FRAMES))
                if sampled == 1:
                    selected_times = [float(start)]
                else:
                    step = duration / (sampled - 1)
                    selected_times = [
                        float(start) + step * index for index in range(sampled)
                    ]
        elif fps is not None:
            raise FileMemError(
                "Video frame rate needs a start and end range.",
                "invalid_tool",
                2,
            )
        else:
            selected_times = [0.0]
        requested_times = [round(moment, 3) for moment in selected_times]
        if len(set(requested_times)) != len(requested_times):
            raise FileMemError(
                "Video frame times must be unique at millisecond precision.",
                "invalid_tool",
                2,
            )
        source = self._source(source_id)
        scoped = self._scoped_paths(source, [path])
        if not scoped or len(scoped) != 1:
            raise FileMemError(
                "Video inspection requires one source-relative video path.",
                "invalid_tool",
                2,
            )
        target = scoped[0]
        if target.suffix.lower() not in VIDEO_SUFFIXES:
            raise FileMemError(
                "Video inspection requires a supported video path.", "invalid_tool", 2
            )
        try:
            info = safe_stat(target)
        except OSError as exc:
            raise FileMemError("Video is unavailable.", "invalid_tool", 2) from exc
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise FileMemError(
                "Video inspection requires a single regular, non-linked file.",
                "invalid_tool",
                2,
            )
        with self.lock:
            settings = self.store.settings()
            self._authorize_vision(source_id, settings)
            decoder = video_media.decoder_path(
                settings.get("ingestion.video.ffmpeg_path", "")
            )
        if decoder is None:
            raise FileMemError(
                "No external video decoder (ffmpeg) is available for frame extraction.",
                "parser_video_decoder",
                1,
            )
        with open_source(target) as (fd, media):
            content_hash = media_signature_from_fd(fd, media)

            endpoint, vision_model = self._vision_destination(settings)
            prompt_version = prompt_load("vision")["version"]
            import inspect
            from filemem.providers.vision_gateway import image_request_profile
            profile = image_request_profile(settings, prompt_content("vision"))
            profile["processing_fingerprint"] = processing_fingerprint(
                settings, "builtin.vision.inspect", "image_query")
            profile["video_implementation"] = hashlib.sha256(
                inspect.getsource(VideoUseCases.inspect_video).encode()).hexdigest()
            prompt_version += "/request:v2:" + digest(json.dumps(profile, sort_keys=True, separators=(",", ":")))
            cacheable = question is None
            cached_frames = {}
            if cacheable:
                with self.lock:
                    for row in self.store.db.execute(
                        "SELECT seconds, locator, observation FROM video_observations "
                        "WHERE source_id=? AND path=? AND version=? AND model=? "
                        "AND prompt_version=?",
                        (
                            source_id,
                            str(target),
                            content_hash,
                            str(vision_model),
                            prompt_version,
                        ),
                    ):
                        cached_frames[round(row["seconds"], 3)] = {
                            "locator": row["locator"],
                            "observation": row["observation"],
                        }

            def check():
                with self.lock:
                    if not self._allowed(target, self._source(source_id)):
                        raise FileMemError(
                            "Video access was revoked.", "permission_denied", 4
                        )

            verified = [False]

            @contextmanager
            def authorize(started):
                with self.lock:
                    if not self._allowed(
                        target, self._source(source_id)
                    ) or identity(safe_stat(target)) != identity(info):
                        raise FileMemError(
                            "Video source changed or was denied.",
                            "permission_denied",
                            4,
                        )
                    if started and not verified[0]:
                        if media_signature_from_fd(fd, media) != content_hash:
                            raise FileMemError(
                                "Video changed before upload.", "state_changed", 4
                            )
                        verified[0] = True
                    yield

            with authorize(False):
                pass
            prompt = prompt_content("vision")
            if question:
                prompt = f"{prompt}\n\nAnswer this question about the video: {question}"
            frames = []
            for moment in selected_times:
                key = round(moment, 3)
                if cacheable and key in cached_frames:
                    reused = cached_frames[key]
                    frames.append(
                        {
                            "time": key,
                            "locator": reused["locator"],
                            "observation": reused["observation"],
                            "cached": True,
                        }
                    )
                    continue
                data = self.provider_work(video_media.frame_jpeg, decoder, fd, moment, check)
                if not data:
                    continue
                frame_prompt = (
                    f"{prompt}\n\nThis frame was captured near "
                    f"{moment:.3f} seconds of the video."
                )
                usage = {}
                started = time.monotonic()
                text = None
                recorder = self._processing_usage_recorder("vision", source_id, target, settings,
                    detail={"stage": "query", "tool": "inspect_video", "time": key})
                try:
                    with recorder.attempt(usage, inputs=[data], prompt=frame_prompt):
                        text, _ = self.provider_work(self.vision_gateway.describe,
                            settings, data, "image/jpeg", frame_prompt, authorize, check, usage)
                finally:
                    recorder(
                        started_at=started,
                        duration_ms=(time.monotonic() - started) * 1000,
                        request_bytes=len(data),
                        response_bytes=(len(text) if isinstance(text, str) else None),
                        usage=usage,
                        detail={"tool": "inspect_video", "time": key},
                    )
                observation = text.strip() if isinstance(text, str) else ""
                if not observation:
                    continue
                locator = f"video:{moment:.3f}s"
                if cacheable:
                    with self.lock, self.store.db:
                        self.store.db.execute(
                            "INSERT OR REPLACE INTO video_observations "
                            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                digest(
                                    f"video:{source_id}:{target}:{content_hash}:"
                                    f"{vision_model}:{prompt_version}:{key}"
                                ),
                                source_id,
                                str(target),
                                content_hash,
                                str(vision_model),
                                prompt_version,
                                key,
                                locator,
                                observation,
                                time.time(),
                            ),
                        )
                        self.store.db.execute(
                            "DELETE FROM video_observations "
                            "WHERE source_id=? AND path=? AND version<>?",
                            (source_id, str(target), content_hash),
                        )
                        self.store.db.execute(
                            "DELETE FROM video_observations WHERE id IN ("
                            "SELECT id FROM video_observations WHERE source_id=? "
                            "AND path=? AND version=? AND model=? "
                            "ORDER BY created_at DESC LIMIT -1 OFFSET ?)",
                            (
                                source_id,
                                str(target),
                                content_hash,
                                str(vision_model),
                                MAX_VIDEO_OBSERVATIONS,
                            ),
                        )
                frames.append(
                    {
                        "time": key,
                        "locator": locator,
                        "observation": observation,
                        "cached": False,
                    }
                )
        if not frames:
            raise FileMemError(
                "No video frame could be decoded or described at the requested times.",
                "parser_video_decoder",
                1,
            )
        try:
            relative = target.relative_to(Path(source["root"])).as_posix()
        except ValueError:
            relative = str(target)
        first, last = frames[0]["time"], frames[-1]["time"]
        locator = (
            f"video:{first:.3f}s"
            if len(frames) == 1
            else f"video:{first:.3f}-{last:.3f}s"
        )
        merged = "\n\n".join(
            f"[{frame['locator']}] {frame['observation']}" for frame in frames
        )
        reused = sum(1 for frame in frames if frame.get("cached"))
        processed_times = [frame["time"] for frame in frames]
        processed_set = set(processed_times)
        omitted_times = [moment for moment in requested_times if moment not in processed_set]
        return {
            "source_id": source_id,
            "path": relative,
            "media_type": "video",
            "times": [frame["time"] for frame in frames],
            "requested_times": requested_times,
            "processed_times": processed_times,
            "omitted_times": omitted_times,
            "frames": frames,
            "locator": locator,
            "observation_kind": "vlm_video_observation",
            "model": vision_model,
            "observation": merged,
            "cached": reused,
            "coverage": (
                "Bounded sampled-frame model observation from the configured vision "
                "backend. Generic frames are cached per file version, model and prompt, "
                f"so {reused} of {len(frames)} observations were reused. Requested "
                f"{len(requested_times)} timestamps; processed {len(processed_times)} "
                f"and omitted {len(omitted_times)}. Frames cover only the requested "
                "times, so this is not proof of the video's full "
                "content, ordering or absence; a model-generated description is not "
                "source text and no raw frame is returned as a citation."
            ),
        }

    def video_frontier(self, source_id, path, limit=8, window=30.0):
        """Return bounded unwatched windows for the current indexed video version."""
        if type(limit) is not int or not 1 <= limit <= 32:
            raise FileMemError("Video frontier limit must be 1–32.", "invalid_tool", 2)
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, float))
            or not math.isfinite(window)
            or not 0 < window <= 600
        ):
            raise FileMemError("Video frontier window must be 0–600 seconds.", "invalid_tool", 2)
        source = self._source(source_id)
        scoped = self._scoped_paths(source, [path])
        if len(scoped) != 1 or scoped[0].suffix.lower() not in VIDEO_SUFFIXES:
            raise FileMemError("Video frontier requires one supported video path.", "invalid_tool", 2)
        target = scoped[0]
        info = safe_stat(target)
        if info is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise FileMemError("Video frontier requires a regular, non-linked file.", "invalid_tool", 2)
        with self.lock:
            if not self._allowed(target, source):
                raise FileMemError("Video access was revoked.", "permission_denied", 4)
            row = self.store.db.execute(
                "SELECT d.id, d.version FROM documents d WHERE d.source_id=? AND d.path=?",
                (source_id, str(target)),
            ).fetchone()
            if row is None:
                raise FileMemError("Video is not indexed.", "stale_evidence", 4)
            details = self.store.db.execute(
                "SELECT payload FROM extraction_details WHERE document_id=?", (row["id"],)
            ).fetchone()
            extracted = self.store.db.execute(
                "SELECT text FROM extracted_text WHERE document_id=?", (row["id"],)
            ).fetchone()
            annotations = []
            if details is not None:
                try:
                    annotations = json.loads(details["payload"]).get("annotations", [])
                except (TypeError, ValueError):
                    annotations = []
            durations = [
                float(track["duration_seconds"])
                for annotation in annotations
                if isinstance(annotation, dict) and annotation.get("kind") == "video_probe"
                for track in annotation.get("tracks", [])
                if isinstance(track, dict)
                and track.get("type") == "video"
                and isinstance(track.get("duration_seconds"), (int, float))
                and math.isfinite(float(track["duration_seconds"]))
                and float(track["duration_seconds"]) > 0
            ]
            if extracted is not None:
                durations.extend(
                    float(value)
                    for value in re.findall(r"duration_seconds:\s*([0-9]+(?:\.[0-9]+)?)", extracted["text"])
                    if float(value) > 0
                )
            if not durations:
                raise FileMemError("Video duration is unavailable.", "parser_video_probe", 1)
            duration = min(max(durations), video_media.MAX_VIDEO_SECONDS)
            version = self._content_hash(target)
            rows = self.store.db.execute(
                "SELECT start_s, end_s FROM video_memory_nodes "
                "WHERE source_id=? AND path=? AND version=? ORDER BY start_s",
                (source_id, str(target), version),
            ).fetchall()
        intervals = []
        for row in rows:
            start = max(0.0, min(duration, float(row["start_s"])))
            end = max(start, min(duration, float(row["end_s"])))
            if end > start:
                intervals.append((start, end))
        intervals.sort()
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        gaps = []
        cursor = 0.0
        for start, end in merged:
            if start > cursor:
                gaps.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < duration:
            gaps.append((cursor, duration))
        suggestions = []
        for start, end in gaps:
            cursor = start
            while cursor < end and len(suggestions) < limit:
                suggestions.append({"start": round(cursor, 3), "end": round(min(end, cursor + window), 3), "reason": "unwatched"})
                cursor += window
        try:
            relative = target.relative_to(Path(source["root"])).as_posix()
        except ValueError:
            relative = str(target)
        return {
            "source_id": source_id,
            "path": relative,
            "duration_seconds": round(duration, 3),
            "watched": [{"start": round(start, 3), "end": round(end, 3)} for start, end in merged],
            "gaps": [{"start": round(start, 3), "end": round(end, 3)} for start, end in gaps[:limit]],
            "suggestions": suggestions,
            "coverage": "Deterministic frontier over persisted watched intervals for the current source version; suggestions are bounded seek windows and do not inspect pixels, call a model or prove that an event is absent.",
        }

    def watch_video(self, source_id, path, start=0.0, end=None, fps=0.1, count=8):
        """Inspect and persist one coarse temporal node.

        Only the watched window is
        observed, and its coverage is explicitly limited to the delivered
        timestamps. It never claims that the rest of the video was inspected.
        """
        self._require_escalation_enabled()
        if type(start) not in (int, float) or start < 0:
            raise FileMemError("Video watch start must be non-negative.", "invalid_tool", 2)
        if end is None:
            end = float(start) + 60.0
        if type(end) not in (int, float) or end <= start:
            raise FileMemError("Video watch needs start < end.", "invalid_tool", 2)
        if type(fps) not in (int, float) or fps <= 0:
            raise FileMemError("Video watch fps must be positive.", "invalid_tool", 2)
        result = self.inspect_video(
            source_id, path, None, None, float(start), float(end), count, float(fps)
        )
        source = self._source(source_id)
        target = self._scoped_paths(source, [path])[0]
        version = self._content_hash(target)
        facts = [frame["observation"] for frame in result["frames"]]
        node_id = digest(
            f"video-node:{source_id}:{target}:{version}:{start}:{end}:coarse"
        )
        sampling = json.dumps({"fps": float(fps), "times": result["times"]}, sort_keys=True)
        with self.lock, self.store.db:
            self.store.db.execute(
                "INSERT OR REPLACE INTO video_memory_nodes "
                "(id,source_id,path,version,parent_id,start_s,end_s,depth,kind,summary,facts,sampling,coverage,model,prompt_version,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    node_id, source_id, str(target), version, None, float(start),
                    float(end), 0, "coarse", result["observation"],
                    json.dumps(facts, ensure_ascii=False), sampling,
                    result["coverage"], result["model"], "vision", time.time(),
                ),
            )
        result.update({"node_id": node_id, "kind": "coarse", "parent_id": None,
                       "coverage_receipt": {"requested": [float(start), float(end)],
                                             "processed": result["times"],
                                             "exhaustive": False}})
        return result

    @staticmethod
    def _event_actors(value):
        try:
            actors = json.loads(value or "[]")
        except (TypeError, ValueError):
            return []
        if not isinstance(actors, list):
            return []
        return [item for item in actors if isinstance(item, str)][:64]

    def search_video_memory(self, source_id, path, query, limit=8, cursor=None):
        """Search persisted temporal nodes without reading raw video."""
        if (not isinstance(query, str) or not query.strip() or len(query) > 4000
                or type(limit) is not int or not 1 <= limit <= 20):
            raise FileMemError("Video memory search needs a bounded query and limit 1–20.", "invalid_tool", 2)
        source = self._source(source_id)
        target = self._scoped_paths(source, [path])[0]
        with self.lock:
            if not self._allowed(target, source):
                raise FileMemError("Video access was revoked.", "permission_denied", 4)
        if not target.is_file():
            raise FileMemError("Video is unavailable.", "stale_evidence", 4)
        version = self._content_hash(target)
        terms = [term.casefold() for term in re.findall(r"\w+", query)[:32]]
        scope = digest(json.dumps([source_id, str(target), terms], ensure_ascii=False))
        after = None
        if cursor is not None:
            match = (re.fullmatch(VIDEO_MEMORY_CURSOR_PATTERN, cursor)
                     if isinstance(cursor, str) and len(cursor) <= 320 else None)
            if not match or match[1] != scope:
                raise FileMemError("Video search cursor does not match this source, path or query.", "invalid_tool", 2)
            if match[2] != digest(version):
                raise FileMemError("Video changed since the search page; start a fresh search.", "stale_evidence", 4)
            try:
                start = float.fromhex(match[3])
            except (ValueError, OverflowError) as exc:
                raise FileMemError("Invalid video search cursor.", "invalid_tool", 2) from exc
            if not math.isfinite(start) or start < 0:
                raise FileMemError("Invalid video search cursor.", "invalid_tool", 2)
            after = (start, match[4])
        with self.lock:
            params = (source_id, str(target), version)
            where = "source_id=? AND path=? AND version=?"
            if after is not None:
                if self.store.db.execute(
                    "SELECT 1 FROM video_memory_nodes WHERE " + where + " AND start_s=? AND id=?",
                    (*params, *after),
                ).fetchone() is None:
                    raise FileMemError("Video memory cursor anchor was removed; start a fresh search.", "stale_evidence", 4)
                where += " AND (start_s,id) > (?,?)"
                params = (*params, *after)
            rows = self.store.db.execute(
                "SELECT * FROM video_memory_nodes WHERE " + where +
                " ORDER BY start_s,id LIMIT ?", (*params, MAX_VIDEO_MEMORY_SCAN_NODES),
            ).fetchall()
            # One metadata-only lookahead; never score or load >512 node bodies.
            has_more = bool(rows and self.store.db.execute(
                "SELECT 1 FROM video_memory_nodes WHERE source_id=? AND path=? AND version=? "
                "AND (start_s,id) > (?,?) LIMIT 1",
                (source_id, str(target), version, rows[-1]["start_s"], rows[-1]["id"]),
            ).fetchone())
        next_cursor = (f"vm1.{scope}.{digest(version)}.{float(rows[-1]['start_s']).hex()}.{rows[-1]['id']}"
                       if has_more else None)
        hits = []
        for row in rows:
            haystack = (row["summary"] + " " + row["facts"]).casefold()
            score = sum(term in haystack for term in terms)
            if score:
                try:
                    sampling = json.loads(row["sampling"])
                except (TypeError, ValueError):
                    sampling = {}
                processed = sampling.get("times", []) if isinstance(sampling, dict) else []
                hits.append({"node_id": row["id"], "parent_id": row["parent_id"],
                             "start": row["start_s"], "end": row["end_s"],
                             "kind": row["kind"], "summary": row["summary"],
                             "source_version": row["version"],
                             "locator": f"video:{row['start_s']:.3f}-{row['end_s']:.3f}s",
                             "sampling": sampling,
                             "coverage_receipt": {
                                 "requested": [row["start_s"], row["end_s"]],
                                 "processed": processed if isinstance(processed, list) else [],
                                 "exhaustive": False,
                             },
                             "coverage": row["coverage"], "score": score,
                             "citable": False,
                             "next_action": "Use revisit_video for a focused, citable frame observation."})
        hits.sort(key=lambda item: (-item["score"], item["start"], item["node_id"]))
        with self.lock:
            if not self._allowed(target, self._source(source_id)):
                raise FileMemError("Video access was revoked.", "permission_denied", 4)
            if self._content_hash(target) != version:
                raise FileMemError("Video changed during memory search.", "stale_evidence", 4)
        return {"source_id": source_id, "path": path, "query": query,
                "nodes": hits[:limit], "next_cursor": next_cursor,
                "scan": {"scanned_nodes": len(rows), "scan_limit": MAX_VIDEO_MEMORY_SCAN_NODES,
                         "has_more": has_more, "matched_in_window": len(hits),
                         "returned_matches": min(limit, len(hits)),
                         "omitted_matches": max(0, len(hits) - limit),
                         "ranking_scope": "current_scan_window", "exhaustive": False},
                "coverage": "Each page ranks at most 512 persisted nodes in start/id order for the current source version. Follow next_cursor with the same path/query even when nodes is empty. Top-k omissions and unwatched intervals remain unverified; no page establishes absence, exhaustive coverage or a complete snapshot across memory changes."}

    def revisit_video(self, source_id, path, node_id, question, fps=1.0, count=8):
        """Refine one persisted node and write a child observation."""
        if not isinstance(question, str) or not question.strip():
            raise FileMemError("Video revisit requires a focus question.", "invalid_tool", 2)
        source = self._source(source_id)
        target = self._scoped_paths(source, [path])[0]
        with self.lock:
            if not self._allowed(target, source):
                raise FileMemError("Video access was revoked.", "permission_denied", 4)
        version = self._content_hash(target)
        with self.lock:
            row = self.store.db.execute(
                "SELECT * FROM video_memory_nodes WHERE id=? AND source_id=? AND path=? AND version=?",
                (node_id, source_id, str(target), version),
            ).fetchone()
        if row is None:
            raise FileMemError("Video memory node is missing or stale for this video.", "stale_evidence", 4)
        result = self.inspect_video(
            source_id, path, question, None, row["start_s"], row["end_s"], count, fps
        )
        child_id = digest(f"video-node:{node_id}:{version}:{question}:{fps}")
        with self.lock, self.store.db:
            self.store.db.execute(
                "INSERT OR REPLACE INTO video_memory_nodes "
                "(id,source_id,path,version,parent_id,start_s,end_s,depth,kind,summary,facts,sampling,coverage,model,prompt_version,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (child_id, source_id, str(target), version, node_id, row["start_s"],
                 row["end_s"], row["depth"] + 1, "refined", result["observation"],
                 json.dumps([frame["observation"] for frame in result["frames"]], ensure_ascii=False),
                 json.dumps({"fps": fps, "times": result["times"], "focus": question}, sort_keys=True),
                 result["coverage"], result["model"], "vision", time.time()),
            )
        result.update({"node_id": child_id, "parent_id": node_id, "kind": "refined",
                       "coverage_receipt": {"requested": [row["start_s"], row["end_s"]],
                                             "processed": result["times"], "exhaustive": False}})
        return result
