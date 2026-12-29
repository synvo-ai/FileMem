"""Background worker that keeps daemon and provider I/O off the UI thread."""

import os
import queue
import threading
import time
from filemem.errors import FileMemError
from filemem.interfaces.tui.input import Completion

_MAX_FOLDER_ENTRIES = 2000
_MAX_MATCHES = 50


def folder_matches(prefix: str) -> list[str]:
    """Return folder paths that complete PREFIX, as the user typed them.

    Lists names of folders only, never file contents, and stops after a fixed
    number of directory entries so a huge folder cannot stall the screen.
    """
    typed = "~/" if prefix == "~" else (prefix or "")
    if typed.startswith("~") and not typed.startswith("~/"):
        return []  # ~user forms are not expanded here.
    expanded = os.path.expanduser(typed) if typed.startswith("~") else typed
    parent, _, start = expanded.rpartition("/")
    shown_parent = typed[: len(typed) - len(start)]
    directory = (parent or "/") if "/" in expanded else "."
    matches = []
    try:
        with os.scandir(directory) as entries:
            for count, entry in enumerate(entries):
                if count >= _MAX_FOLDER_ENTRIES or len(matches) >= _MAX_MATCHES:
                    break
                if not entry.name.startswith(start):
                    continue
                if entry.name.startswith(".") and not start.startswith("."):
                    continue
                try:
                    if entry.is_dir():
                        matches.append(shown_parent + entry.name + "/")
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(matches)


class Worker:
    """One bounded daemon thread: quitting never waits for the provider timeout."""

    def __init__(self, client):
        self.client = client
        self.jobs = queue.Queue(maxsize=1)
        self.results = queue.Queue(maxsize=64)
        self.stopping = threading.Event()
        self.control_lock = threading.Lock()
        self.thread = threading.Thread(
            target=self._run, name="filemem-tui-io", daemon=True
        )
        self.thread.start()

    def submit(self, job_id: int, operation: str, args: dict):
        self.jobs.put_nowait((job_id, operation, args))

    def _run(self):
        try:
            while not self.stopping.is_set():
                try:
                    job_id, operation, args = self.jobs.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    if operation == "connect":
                        result = self.client.connect()
                    elif operation == "snapshot":
                        result = self.client.snapshot()
                    elif operation == "ask":
                        result = None
                        stream = self.client.stream(**args)
                        try:
                            for event in stream:
                                if self.stopping.is_set():
                                    break
                                if event["type"] == "final":
                                    result = event["result"]
                                else:
                                    self._publish(
                                        Completion(job_id, operation, event=event)
                                    )
                        finally:
                            stream.close()
                        if result is None and not self.stopping.is_set():
                            raise FileMemError(
                                "No validated final answer received. Draft discarded."
                            )
                    else:
                        result = self.client.request(operation, **args)
                    completion = Completion(job_id, operation, result=result)
                except FileMemError as exc:
                    completion = Completion(
                        job_id,
                        operation,
                        error=str(exc),
                        error_code=exc.code,
                        permission_request=exc.permission_request,
                    )
                except Exception:
                    # Never render provider bodies, credentials, or arbitrary tracebacks.
                    completion = Completion(
                        job_id,
                        operation,
                        error="Unexpected client error. No operation was retried; inspect service status.",
                    )
                self._publish(completion)
        finally:
            self.client.close()

    def close(self):
        self.stopping.set()

    def cancel(self, job_id, session):
        """A separate bounded control request cannot queue behind the answer stream."""
        if not self.control_lock.acquire(blocking=False):
            return

        def request_cancel():
            try:
                self.client.request("cancel_run", session=session)
                message = "Cancellation requested; waiting for the next agent boundary."
            except FileMemError as exc:
                message = "Cancellation not confirmed: " + str(exc)
            except Exception:
                message = "Cancellation request failed; no automatic retry."
            finally:
                self.control_lock.release()
            self._publish(
                Completion(
                    job_id, "ask", event={"type": "progress", "message": message}
                )
            )

        threading.Thread(
            target=request_cancel, name="filemem-tui-cancel", daemon=True
        ).start()

    def watch_job(self, job_id: str, root: str, interval=1.5, limit_seconds=6 * 3600):
        """Follow one indexing job in its own thread and report when it ends.

        Read-only polling of job_show; it never retries or changes the job.
        """
        def follow():
            deadline = time.monotonic() + limit_seconds
            while not self.stopping.is_set() and time.monotonic() < deadline:
                try:
                    job = self.client.request("job_show", job_id=job_id)
                except FileMemError:
                    return
                except Exception:
                    return
                if job.get("state") not in {"queued", "running"}:
                    self._publish(Completion(-1, "job_watch", result={"job": job, "root": root}))
                    return
                self.stopping.wait(interval)

        threading.Thread(target=follow, name="filemem-tui-job", daemon=True).start()

    def list_folders(self, request_id: int, prefix: str):
        """List folders matching a typed path in a separate thread (Tab completion)."""
        def run():
            self._publish(Completion(request_id, "folders", result=folder_matches(prefix)))

        threading.Thread(target=run, name="filemem-tui-folders", daemon=True).start()

    def _publish(self, completion):
        while not self.stopping.is_set():
            try:
                self.results.put(completion, timeout=0.1)
                return
            except queue.Full:
                continue
