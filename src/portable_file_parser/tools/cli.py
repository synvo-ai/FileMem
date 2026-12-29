"""CLI for explicitly invoked, resource-intensive perception tools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from portable_file_parser.tools.contracts import Endpoint, ToolLimits, ToolOptions
from portable_file_parser.tools.runner import TOOLS, run_tool


def _indices(text):
    values = []
    for item in text.split(","):
        if "-" in item:
            start, end = map(int, item.split("-", 1))
            if end < start or end - start > 10000:
                raise argparse.ArgumentTypeError("invalid or excessive selector range")
            values.extend(range(start, end + 1))
        else:
            values.append(int(item))
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=TOOLS)
    parser.add_argument("path", type=Path)
    parser.add_argument("--config", type=Path, help="JSON ToolOptions, including endpoint objects and limits")
    parser.add_argument("--pages", type=_indices, help="1-based pages, e.g. 1,3-5")
    parser.add_argument("--frames", type=_indices, help="0-based decode-order frame indices")
    parser.add_argument("--segment", action="append", help="start:end seconds; repeat for disjoint intervals")
    for name in ("start", "end", "fps", "pdf-dpi", "window-seconds", "audio-chunk-seconds"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--max-image-resolution", type=int)
    parser.add_argument("--query")
    parser.add_argument("--language")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    values = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    for name in ("pages", "frames", "start", "end", "fps", "pdf_dpi", "window_seconds", "audio_chunk_seconds",
                 "max_image_resolution", "query", "language", "model_dir"):
        value = getattr(args, name)
        if value is not None:
            values[name] = value
    if args.segment:
        values["segments"] = [tuple(map(float, item.split(":"))) for item in args.segment]
    for name in ("mineru", "vision", "audio"):
        if values.get(name) is not None:
            values[name] = Endpoint(**values[name])
    values["limits"] = ToolLimits(**values.get("limits", {}))
    if values.get("model_dir"):
        values["model_dir"] = Path(values["model_dir"])
    try:
        result = run_tool(args.path, args.tool, ToolOptions(**values))
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
