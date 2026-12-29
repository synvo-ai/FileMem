from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from portable_file_parser.processes import run


class ExternalToolError(RuntimeError):
    pass


def executable(*names: str) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def run_json(command: Sequence[str], timeout: int) -> str:
    try:
        result = run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ExternalToolError(f"command timed out after {timeout}s") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "no diagnostic output").strip()[:1000]
        raise ExternalToolError(detail)
    return result.stdout


def office_to_pdf(source: Path, output: Path, timeout: int = 120) -> Path:
    office = executable("soffice", "libreoffice")
    if not office:
        raise ExternalToolError("LibreOffice is not installed or not on PATH")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="portable-office-") as work:
        work_path = Path(work)
        incoming = work_path / ("input" + source.suffix)
        out_dir = work_path / "out"
        profile = work_path / "profile"
        out_dir.mkdir()
        profile.mkdir()
        shutil.copyfile(source, incoming)
        command = [
            office, "--headless", "--nologo", "--nofirststartwizard", "--nodefault",
            "--nolockcheck", "--norestore", f"-env:UserInstallation=file://{profile}",
            "--convert-to", "pdf", "--outdir", str(out_dir), str(incoming),
        ]
        env = {**os.environ, "HOME": work, "TMPDIR": work}
        try:
            result = run(command, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired as exc:
            raise ExternalToolError(f"LibreOffice timed out after {timeout}s") from exc
        candidates = list(out_dir.glob("*.pdf"))
        if result.returncode != 0 or not candidates:
            detail = (result.stderr or result.stdout or "no PDF output").strip()[:1000]
            raise ExternalToolError(f"LibreOffice conversion failed: {detail}")
        with candidates[0].open("rb") as stream:
            signature = stream.read(5)
        if signature != b"%PDF-":
            raise ExternalToolError("LibreOffice produced invalid PDF data")
        shutil.copyfile(candidates[0], output)
    return output


def ffprobe(path: Path, timeout: int = 30) -> dict:
    import json

    probe = executable("ffprobe")
    if not probe:
        raise ExternalToolError("ffprobe is not installed or not on PATH")
    text = run_json([probe, "-v", "error", "-protocol_whitelist", "file,pipe", "-show_format", "-show_streams", "-show_chapters", "-show_programs", "-of", "json", str(path)], timeout)
    result = json.loads(text)
    from portable_file_parser.utils import relative_path
    if "filename" in result.get("format", {}):
        result["format"]["filename"] = relative_path(path)
    return result


def ffmpeg_convert(source: Path, output: Path, arguments: Sequence[str], timeout: int = 120) -> Path:
    ffmpeg = executable("ffmpeg")
    if not ffmpeg:
        raise ExternalToolError("ffmpeg is not installed or not on PATH")
    output.parent.mkdir(parents=True, exist_ok=True)
    run_json([ffmpeg, "-y", "-v", "error", "-i", str(source), *arguments, str(output)], timeout)
    if not output.exists() or not output.stat().st_size:
        raise ExternalToolError("ffmpeg did not produce a non-empty artifact")
    return output
