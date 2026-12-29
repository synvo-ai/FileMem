"""Child processes that never outlive the call that started them."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path


def descendants(pid: int) -> list[int]:
    """List live descendants of a process, parents first; empty without /proc."""
    children: dict[int, list[int]] = {}
    try:
        entries = [entry for entry in os.listdir("/proc") if entry.isdigit()]
    except OSError:
        return []
    for entry in entries:
        try:
            # The command name may contain spaces and parentheses; fields follow the last ")".
            fields = Path("/proc", entry, "stat").read_text(errors="replace").rpartition(")")[2].split()
        except OSError:
            continue
        if len(fields) > 1 and fields[0] != "Z":
            children.setdefault(int(fields[1]), []).append(int(entry))
    found, queue = [], [pid]
    while queue:
        for child in children.get(queue.pop(0), []):
            found.append(child)
            queue.append(child)
    return found


def _signal(pid: int, number: int) -> None:
    try:
        os.kill(pid, number)
    except (ProcessLookupError, PermissionError):
        pass


def kill_tree(process: subprocess.Popen) -> None:
    """Kill a child with everything it started, then reap it.

    ``Popen.kill`` reaches only the direct child: launchers such as soffice
    would leave their real worker running. The tree is stopped before it is
    killed so that it cannot start further processes in between.
    """
    if process.poll() is None:
        stopped: list[int] = []
        _signal(process.pid, signal.SIGSTOP)
        while new := [pid for pid in descendants(process.pid) if pid not in stopped]:
            for pid in new:
                _signal(pid, signal.SIGSTOP)
            stopped.extend(new)
        for pid in stopped:
            _signal(pid, signal.SIGKILL)
        process.kill()
    process.wait()


def run(command, *, timeout: float | None = None, **options) -> subprocess.CompletedProcess:
    """``subprocess.run`` for tools that start helpers of their own."""
    if options.pop("capture_output", False):
        options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with subprocess.Popen(command, **options) as process:
        try:
            output, errors = process.communicate(timeout=timeout)
        except BaseException:
            kill_tree(process)
            raise
    return subprocess.CompletedProcess(process.args, process.returncode, output, errors)


def kill_descendants() -> None:
    """Kill every process started, directly or not, by the current one."""
    for pid in descendants(os.getpid()):
        _signal(pid, signal.SIGKILL)
