"""Inspecting one image or a bounded batch of images."""

import json
from pathlib import Path

from filemem.agent.messages import facade_enabled
from filemem.agent.perception.image_limits import (
    DEFAULT_IMAGE_INSPECTIONS_PER_RUN,
    IMAGE_BATCH_STOP_CODES,
    MAX_IMAGE_BATCH_PATHS,
)
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.harness.contracts import ToolCall
from filemem.ingestion import IMAGE_SUFFIXES


class ImageInspection(RunService):
    """Inspecting one image or a bounded batch of images."""

    def budget(self):
        """Per-answer rendered-image allowance; time and media budgets still bound it."""
        return self.run.settings.get("models.vision.max_inspections_per_run", DEFAULT_IMAGE_INSPECTIONS_PER_RUN)

    def batch_paths(self, call):
        """Exact image paths of a facade ``read`` that batches 2–8 whole images, else None."""
        if call.name != "read" or not facade_enabled(self.run.settings):
            return None
        try:
            args = json.loads(call.arguments)
        except (TypeError, ValueError, RecursionError):
            return None
        paths = args.get("paths") if isinstance(args, dict) else None
        if (not isinstance(paths, list) or not 2 <= len(paths) <= MAX_IMAGE_BATCH_PATHS
                or any(not isinstance(path, str) or not path or len(path) > 1000 for path in paths)
                or len(set(paths)) != len(paths)
                or any(Path(path).suffix.casefold() not in IMAGE_SUFFIXES for path in paths)
                or set(args) - {"source_id", "paths", "question", "limit"}):
            return None
        return paths

    def inspect_batch(self, call, paths):
        """Inspect several whole images in one model turn, one guarded image read each.

        Every image goes through the ordinary single-image ``read`` path, so
        access, content hashing, caching and observation registration are
        unchanged; each batched image is charged to the per-answer image
        inspection allowance and the batch stops when it is used up. The batch counts as one tool
        call; one image failing does not discard the others. Only the listed
        images are inspected, so the batch never establishes absence.
        """
        args = json.loads(call.arguments)
        single = {key: args[key] for key in ("source_id", "question") if args.get(key)}
        results, consumed = [], 0
        for index, path in enumerate(paths, 1):
            before = self.run.tool_calls
            try:
                if self.run.image_inspection_calls >= self.budget():
                    raise FileMemError("The image inspection allowance for this answer is used up.",
                                     "vision_inspection_budget", 1)
                observed = self.run.tools._dispatch_in_pass(ToolCall(
                    f"{call.id}#image{index}", "read",
                    json.dumps({**single, "path": path}, ensure_ascii=False)))
            except FileMemError as exc:
                consumed += self.run.tool_calls - before
                results.append({"path": path, "error": {"code": exc.code, "message": str(exc)}})
                if exc.code in IMAGE_BATCH_STOP_CODES:
                    results.extend({"path": rest, "skipped": True} for rest in paths[index:])
                    break
                continue
            consumed += self.run.tool_calls - before
            # A single facade image read is not charged to the allowance; a sweep is.
            self.run.image_inspection_calls += 1
            results.append({"path": path, **observed} if isinstance(observed, dict)
                           else {"path": path, "result": observed})
            if isinstance(observed, dict) and observed.get("skipped"):
                results.extend({"path": rest, "skipped": True} for rest in paths[index:])
                break
        # The model asked once; the batch spends one tool call, not one per image.
        self.run.tool_calls -= max(0, consumed - 1)
        missed = [item["path"] for item in results
                  if item.get("skipped") or item.get("error")]
        return {
            "mode": "image_batch",
            "question": args.get("question"),
            "results": results,
            "coverage": {
                "scope": "listed_images_only", "requested": len(paths),
                "inspected": len(paths) - len(missed), "not_inspected": missed,
                "note": ("Each image was inspected separately and cites its own observation. "
                         "Only the listed images were inspected; this does not prove absence elsewhere."),
            },
        }
