"""Tools that transcribe, sample, search or revisit one recording."""

import json

from filemem.agent.planning import task_control
from filemem.agent.perception.policy import MEDIA_INSPECTION_FAILURES
from filemem.agent.service import RunService
from filemem.errors import FileMemError


class RecordingHandlers(RunService):
    """Tools that transcribe, sample, search or revisit one recording."""

    def transcribe_audio(self, request):
        result = self.run.audio.transcribe(request.call)
        # The transcriber checks these arguments itself; delivery, progress and
        # lineage accounting need them too.
        request.args = json.loads(request.call.arguments)
        return result

    def caption(self, request):
        """Run one sparse, dense or question-focused pass over a video."""
        call = request.call
        self.run.video_comparison.require_screening(call)
        if call.name in {"caption_video_dense", "caption_video_query"}:
            self.run.video_comparison.require_breadth(call)
        result = self.run.video.caption(call)
        if call.name == "caption_video_sparse":
            video_args = json.loads(call.arguments)
            self.run.video_sparse_inspected.add((
                video_args["source_id"], video_args["path"],
            ))
        return result

    def screen(self, request):
        task_control.require_plan_before_expensive_comparison(self.run)
        return self.run.video_screen.screen(request.call)

    def scan_video_keyframes(self, request):
        args = request.args
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        try:
            result = self.run.app.scan_video_keyframes(
                args["source_id"], args["path"], args.get("limit", 8)
            )
        except FileMemError as exc:
            if exc.code not in MEDIA_INSPECTION_FAILURES:
                raise
            result = {"error": {"code": exc.code, "message": str(exc)}}
        return result

    def inspect_video(self, request):
        args = request.args
        requested_frames = (
            len(args.get("times", []))
            if isinstance(args.get("times"), list)
            else int(args.get("count", 4))
        )
        if self.run.video_inspection_calls >= 1 or (
            self.run.video_inspection_frames + requested_frames > 12
        ):
            raise FileMemError(
                "Video inspection budget exhausted for this run; "
                "use the existing observations or answer with the bounded coverage.",
                "video_inspection_budget",
                2,
            )
        self.run.video_inspection_calls += 1
        self.run.video_inspection_frames += max(1, requested_frames)
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        try:
            result = self.run.app.inspect_video(
                args["source_id"],
                args["path"],
                args.get("question"),
                args.get("times"),
                args.get("start"),
                args.get("end"),
                args.get("count", 4),
                args.get("fps"),
            )
        except FileMemError as exc:
            if exc.code not in MEDIA_INSPECTION_FAILURES:
                raise
            result = {"error": {"code": exc.code, "message": str(exc)}}
        else:
            result = self.run.observation_store.register(
                args["source_id"], resolved, result,
                "builtin.vision.video.query" if args.get("question")
                else "builtin.vision.video.sampled",
            )
        return result

    def video_frontier(self, request):
        args = request.args
        return self.run.app.video_frontier(
            args["source_id"], args["path"], args.get("limit", 8),
            args.get("window", 30.0)
        )

    def watch_video(self, request):
        args = request.args
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        try:
            result = self.run.app.watch_video(
                args["source_id"], args["path"], args.get("start", 0.0),
                args.get("end"), args.get("fps", 0.1), args.get("count", 8)
            )
        except FileMemError as exc:
            if exc.code not in MEDIA_INSPECTION_FAILURES:
                raise
            result = {"error": {"code": exc.code, "message": str(exc)}}
        else:
            result = self.run.observation_store.register(
                args["source_id"], resolved, result,
                "builtin.vision.video.sampled",
            )
        return result

    def search_video_memory(self, request):
        args = request.args
        return self.run.app.search_video_memory(
            args["source_id"], args["path"], args["query"], args.get("limit", 8),
            cursor=args.get("cursor"),
        )

    def revisit_video(self, request):
        args = request.args
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        try:
            result = self.run.app.revisit_video(
                args["source_id"], args["path"], args["node_id"],
                args["question"], args.get("fps", 1.0), args.get("count", 8)
            )
        except FileMemError as exc:
            if exc.code not in MEDIA_INSPECTION_FAILURES:
                raise
            result = {"error": {"code": exc.code, "message": str(exc)}}
        else:
            result = self.run.observation_store.register(
                args["source_id"], resolved, result,
                "builtin.vision.video.revisit",
            )
        return result
