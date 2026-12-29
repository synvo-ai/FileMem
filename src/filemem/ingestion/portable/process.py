"""Subprocess bridge for the path-oriented portable parser."""

import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache

from filemem.errors import FileMemError
from portable_file_parser.processes import run

_PORTABLE_WORKER_STATUS: bool | None = None
_MISSING_BWRAP_WARNED = False
_LOGGER = logging.getLogger(__name__)


def _direct_worker_enabled() -> bool:
    """Auto-fallback only for a missing executable; 0 explicitly requires bwrap."""
    global _MISSING_BWRAP_WARNED
    preference = os.environ.get("FILEMEM_PORTABLE_BYPASS_BWRAP")
    if preference == "1":
        return True
    if preference == "0" or not sys.platform.startswith("linux"):
        return False
    if shutil.which("bwrap") is not None:
        return False
    if not _MISSING_BWRAP_WARNED:
        _LOGGER.warning(
            "bwrap is not installed: portable parser uses a direct child process "
            "without filesystem isolation; network syscalls remain denied. "
            "Set FILEMEM_PORTABLE_BYPASS_BWRAP=0 to require bwrap."
        )
        _MISSING_BWRAP_WARNED = True
    return True


@lru_cache(maxsize=16)
def _python_abi(executable: str, signature: tuple) -> str:
    # Signature is part of the cache key so replacing the interpreter invalidates it.
    version = subprocess.run(
        [executable, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        timeout=2, check=True,
    ).stdout.strip()
    if len(version.split(".")) != 2 or not all(part.isdecimal() for part in version.split(".")):
        raise FileMemError("Portable parser runtime has an invalid Python version.", "unsupported", 6)
    return version

def portable_worker_available(timeout: float = 2) -> bool:
    """Check parser availability; direct fallback is not filesystem isolation."""
    global _PORTABLE_WORKER_STATUS
    if _direct_worker_enabled():
        return sys.platform.startswith("linux")
    if _PORTABLE_WORKER_STATUS is not None:
        return _PORTABLE_WORKER_STATUS
    bwrap = shutil.which("bwrap")
    if bwrap is None or os.name != "posix":
        _PORTABLE_WORKER_STATUS = False
        return _PORTABLE_WORKER_STATUS
    command = [
        bwrap, "--die-with-parent", "--unshare-all",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "/bin/true",
    ]
    try:
        result = subprocess.run(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        _PORTABLE_WORKER_STATUS = False
    else:
        _PORTABLE_WORKER_STATUS = result.returncode == 0
    return _PORTABLE_WORKER_STATUS


def parse_snapshot(
    data: bytes | bytearray,
    suffix: str,
    *,
    metadata_files: tuple[str, ...] = (),
    timeout: float = 60,
) -> dict:
    """Parse an approved byte snapshot, normally without exposing the caller's tree.

    The portable package currently accepts paths rather than file-like objects.
    bwrap supplies a private read-only view containing only the parser runtime,
    package source and one input directory.  The parser receives no metadata
    workbook defaults; callers must resolve those explicitly at the FileMem layer.
    A missing bwrap executable on Linux selects a bounded direct child process
    with a network-deny filter. Explicit 0 requires bwrap; explicit 1 also
    permits bypassing blocked namespaces. Direct mode does not isolate files.
    """

    if not isinstance(data, (bytes, bytearray)) or not data:
        raise FileMemError("Portable parser requires a non-empty snapshot.", "invalid_tool", 2)
    bwrap = shutil.which("bwrap")
    bypass_bwrap = _direct_worker_enabled()
    if (bwrap is None or os.name != "posix") and not bypass_bwrap:
        raise FileMemError("Portable parser sandbox is unavailable.", "unsupported", 6)
    if bypass_bwrap and not sys.platform.startswith("linux"):
        raise FileMemError("The explicit portable parser bypass is Linux-only.", "unsupported", 6)
    if not bypass_bwrap and not portable_worker_available(timeout=min(timeout, 2)):
        raise FileMemError(
            "Portable parser filesystem sandbox is unavailable in this runtime.",
            "unsupported",
            6,
        )
    # The directory holding both packages: src/ in a checkout, site-packages when installed.
    packages = Path(__file__).resolve().parents[3]
    python = Path(os.environ.get("FILEMEM_PORTABLE_PYTHON", sys.executable))
    parser_source = packages / "portable_file_parser"
    ingestion = packages / "filemem/ingestion/sandbox"
    if not python.is_file() or not parser_source.is_dir():
        raise FileMemError("Portable parser runtime is unavailable.", "unsupported", 6)
    runtime = python.resolve().parent.parent
    python_relative = python.resolve().relative_to(runtime).as_posix()
    python_abi = None
    if not bypass_bwrap:
        try:
            identity = python.resolve().stat()
            python_abi = _python_abi(str(python), (
                identity.st_dev, identity.st_ino, identity.st_size,
                identity.st_mtime_ns, identity.st_ctime_ns,
            ))
        except (OSError, subprocess.SubprocessError) as exc:
            raise FileMemError("Portable parser runtime is unavailable.", "unsupported", 6) from exc
    safe_suffix = suffix.lower().lstrip(".")
    if not safe_suffix.isalnum() or len(safe_suffix) > 12:
        raise FileMemError("Invalid portable parser suffix.", "invalid_tool", 2)
    metadata = []
    for index, value in enumerate(metadata_files):
        source = Path(value).resolve()
        if not source.is_file() or source.name != Path(value).name:
            raise FileMemError("Portable metadata workbook is unavailable.", "invalid_tool", 2)
        metadata.append((source, f"/metadata/{index}-{source.name}"))

    script = (
        "import json,sys,warnings; warnings.filterwarnings('ignore'); "
        "sys.path.insert(0, '/app/src'); "
        "from portable_file_parser import ParseOptions,parse_file; "
        "metadata=tuple(sys.argv[2:]); "
        "print(json.dumps(parse_file('/input/source.' + sys.argv[1], "
        "ParseOptions(verbose=True, parse_email_attachments=False, location_metadata_files=metadata)), ensure_ascii=False))"
    )
    with tempfile.TemporaryDirectory(prefix="filemem-portable-") as root:
        input_dir = Path(root) / "input"
        input_dir.mkdir()
        input_file = input_dir / f"source.{safe_suffix}"
        input_file.write_bytes(data)
        if bypass_bwrap:
            # Missing-bwrap fallback or explicit bypass. This uses a bounded
            # child process and denies network syscalls, but exposes the host
            # filesystem and process user to parser vulnerabilities in inputs.
            direct_script = (
                "import importlib.util,json,sys,warnings; warnings.filterwarnings('ignore'); "
                "sys.path.insert(0,sys.argv[1]); "
                "spec=importlib.util.spec_from_file_location('filemem_parser_worker',sys.argv[2]); "
                "worker=importlib.util.module_from_spec(spec); spec.loader.exec_module(worker); "
                "worker.die_with_parent(); worker.restrict(network_only=True); "
                "from portable_file_parser import ParseOptions,parse_file; "
                "print(json.dumps(parse_file(sys.argv[3],ParseOptions(verbose=True,parse_email_attachments=False,"
                "location_metadata_files=tuple(sys.argv[4:]))),ensure_ascii=False))"
            )
            command = [
                str(python), "-I", "-B", "-c", direct_script,
                str(packages), str(ingestion / "worker.py"),
                str(input_file), *(str(source) for source, _ in metadata),
            ]
            cwd = input_dir
            env = {
                "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
                "HOME": root, "TMPDIR": root,
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            }
        else:
            command = [
                bwrap, "--die-with-parent", "--unshare-all",
                "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/bin", "/bin",
                "--ro-bind", "/lib", "/lib",
                "--ro-bind", "/lib64", "/lib64",
                "--ro-bind", str(parser_source), "/app/src/portable_file_parser",
                "--ro-bind", str(ingestion.parent / "assets"), "/app/src/filemem/ingestion/assets",
                "--ro-bind", str(python.parent.parent), "/venv",
                "--ro-bind", str(runtime), "/runtime",
                "--ro-bind", str(input_dir), "/input",
                "--dir", "/metadata",
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--setenv", "HOME", "/tmp",
                "--setenv", "PYTHONPATH", f"/venv/lib/python{python_abi}/site-packages",
                "--chdir", "/input",
            ]
            for source, target in metadata:
                command.extend(("--ro-bind", str(source), target))
            command.extend((f"/runtime/{python_relative}", "-c", script, safe_suffix))
            command.extend(target for _, target in metadata)
            cwd = None
            env = None
        try:
            completed = run(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=timeout, cwd=cwd, env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise FileMemError("Portable parser exceeded its time limit.", "parser_timeout", 1) from exc
    if completed.returncode != 0:
        raise FileMemError("Portable parser worker failed.", "parser_error", 1)
    try:
        # The worker emits one JSON record after optional library diagnostics.
        # Unicode separators inside JSON strings are content, not record ends.
        result = json.loads(completed.stdout.strip().rsplit("\n", 1)[-1])
    except (TypeError, ValueError) as exc:
        detail = (completed.stderr.strip() or completed.stdout.strip()).replace("\n", " ")[:240]
        raise FileMemError(
            "Portable parser returned invalid JSON." + (f" ({detail})" if detail else ""),
            "parser_error", 1,
        ) from exc
    if not isinstance(result, dict):
        raise FileMemError("Portable parser returned an invalid object.", "parser_error", 1)
    return result
