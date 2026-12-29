"""Daemon-owned background workers; no provider calls or content logging."""

import logging
import threading


class RetentionWorker:
    def __init__(self, application, interval=3600):
        if interval <= 0:
            raise ValueError("Retention interval must be positive")
        self.application = application
        self.interval = interval
        self.stopping = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="filemem-retention", daemon=True
        )

    def _run(self):
        while not self.stopping.wait(self.interval):
            try:
                self.application.expire_sessions()
            except Exception:
                # Exception bodies may contain private paths/database details.
                logging.getLogger(__name__).warning(
                    "Session retention cleanup failed; retrying next interval."
                )

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopping.set()
        # Finish any transaction before the daemon closes the database.
        self.thread.join()


class ReconcileWorker:
    """Polling reconciliation hint source; enqueues paths, never parses/publishes."""

    def __init__(self, application, interval=None):
        self.application = application
        self.interval = interval
        self.stopping = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="filemem-reconcile", daemon=True
        )

    def _run(self):
        while not self.stopping.is_set():
            try:
                interval = self.application.reconcile_once(self.stopping)
            except Exception:
                # Exception bodies may contain private paths/database details.
                logging.getLogger(__name__).warning(
                    "Reconciliation pass failed; retrying next interval."
                )
                interval = 30
            if self.interval is not None:
                interval = self.interval
            if self.stopping.wait(interval):
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopping.set()
        # Finish the in-flight pass before the daemon closes the database.
        self.thread.join()
