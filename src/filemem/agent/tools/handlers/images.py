"""Tools that look at one image or one region of it."""

from filemem.agent.perception.policy import MEDIA_INSPECTION_FAILURES
from filemem.agent.service import RunService
from filemem.errors import FileMemError


class ImageHandlers(RunService):
    """Tools that look at one image or one region of it."""

    def read_image(self, request):
        """Serve a read of an image file with a caption or a focused answer."""
        args = request.args
        focused = bool(args.get("question"))
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        from filemem.files.visual_detail import enabled as table_detail_enabled
        if table_detail_enabled(self.run.settings, args.get("question")):
            result = self.run.pdf_pages.inspect_table(args["source_id"], args["path"], args["question"])
        else:
            result = self.run.app.inspect_image(
                args["source_id"], args["path"], args.get("question"), None
            )
        result = {**result, "mode": result.get("mode") or ("image_query" if focused else "whole_image_caption"),
                  "query": args.get("question") if focused else None}
        return self.run.observation_store.register(
            args["source_id"], resolved, result,
            "builtin.vision.inspect" if focused else "builtin.vision",
        )

    def inspect_image(self, request):
        args = request.args
        from filemem.files.visual_detail import enabled as table_detail_enabled
        table_detail = (table_detail_enabled(self.run.settings, args.get("question"))
                        and not any(k in args for k in ("region", "regions", "attachment", "page")))
        if self.run.image_inspection_calls >= self.run.images.budget():
            raise FileMemError(
                f"This answer reached the {self.run.images.budget()}-image inspection budget; "
                "state the remaining visual coverage limitation.",
                "vision_inspection_budget",
                1,
            )
        if not table_detail:
            self.run.image_inspection_calls += 1
        if self.run.aggregate_search_exhausted and self.run.aggregate_question:
            raise FileMemError(
                "Aggregate coverage is fixed; do not inspect unrelated media. "
                "Use the current candidate evidence and state any coverage limit.",
                "aggregate_search_budget",
                1,
            )
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        try:
            if table_detail:
                result = self.run.pdf_pages.inspect_table(args["source_id"], args["path"], args["question"])
            else:
                # Pass only the selectors that were given, so that extensions
                # written before regions and attachments existed keep working.
                options = {}
                if "regions" in args:
                    options["regions"] = args["regions"]
                elif "region" in args:
                    options["region"] = args["region"]
                if options or "attachment" in args:
                    options["attachment"] = args.get("attachment")
                result = self.run.app.inspect_image(
                    args["source_id"], args["path"], args.get("question"), args.get("page"), **options)
        except FileMemError as exc:
            if exc.code not in MEDIA_INSPECTION_FAILURES:
                raise
            result = {"error": {"code": exc.code, "message": str(exc)}}
        else:
            mode = ("attachment_query" if args.get("attachment") else
                    "image_region_query" if args.get("region") or args.get("regions") else
                    "pdf_page_query" if args.get("page") is not None else "image_query")
            if args.get("question"):
                result = {**result, "mode": result.get("mode") or mode, "query": args["question"]}
            result = self.run.observation_store.register(
                args["source_id"], resolved, result, "builtin.vision.inspect"
            )
        return result
