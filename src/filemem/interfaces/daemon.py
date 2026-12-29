"""Linux/WSL lifecycle and owner client. HTTP is never used for auto-discovery."""

import atexit
import errno
import os
import secrets
import sqlite3
import socket
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from filemem.app.application import Application
from filemem.errors import FileMemError
from filemem.core.maintenance import ReconcileWorker, RetentionWorker
from filemem.core.jobs import IndexWorker
from filemem.core.security import absolute, no_links
from portable_file_parser.processes import kill_descendants, kill_tree

STARTUP_TIMEOUT_SECONDS = 30
SHUTDOWN_GRACE_SECONDS = 3
DEFAULT_TCP_PORT = 8420
STATE_MARKER = ".filemem-state"
STATE_MARKER_CONTENT = "filemem-local-state-v1\n"


def state_root() -> Path:
    chosen = os.environ.get("FILEMEM_HOME")
    return absolute(chosen or str(Path.home() / ".local/state/filemem"))


def prepare(root: Path):
    if sys.platform != "linux":
        raise FileMemError(
            "FileMem supports Linux/WSL. Native Windows/macOS lifecycle is not validated.",
            "unsupported",
            6,
        )
    if not no_links(root):
        raise FileMemError("State directory must not contain symlink components.")
    if root in {Path("/"), Path("/tmp"), Path.home()}:
        raise FileMemError(
            "Choose a dedicated FileMem state subdirectory, not a shared or home root."
        )
    marker = root / STATE_MARKER
    legacy_markers = (root / "instance.lock", root / "startup.lock")
    if marker.is_symlink():
        raise FileMemError(
            "FileMem state marker must not be a symlink.", "permission_denied", 4
        )
    if marker.exists() and not marker.is_file():
        raise FileMemError(
            "FileMem state marker is not a regular file.", "permission_denied", 4
        )
    if marker.is_file():
        try:
            if marker.read_text(encoding="utf-8") != STATE_MARKER_CONTENT:
                raise FileMemError(
                    "FileMem state marker is invalid; refusing this directory."
                )
        except OSError as exc:
            raise FileMemError(
                "Cannot read FileMem state marker.", "permission_denied", 4
            ) from exc
    elif (
        root.exists()
        and any(root.iterdir())
        and not any(path.is_file() for path in legacy_markers)
    ):
        if not _is_filemem_database(root / "state.sqlite3"):
            raise FileMemError(
                "Refusing to use a non-empty directory without a FileMem state marker or valid FileMem database."
            )
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = root.stat()
    if info.st_uid != os.getuid():
        raise FileMemError(
            "State directory must belong to the current OS user.",
            "permission_denied",
            4,
        )
    root.chmod(0o700)
    if stat.S_IMODE(root.stat().st_mode) != 0o700:
        raise FileMemError(
            "State filesystem must enforce private 0700 permissions; choose a Linux FILEMEM_HOME.",
            "permission_denied",
            4,
        )
    if len(os.fsencode(root / "control.sock")) >= 104:
        raise FileMemError(
            "State path is too long for a Unix socket; set FILEMEM_HOME to a shorter private path."
        )
    if not marker.exists():
        try:
            fd = os.open(
                marker,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(STATE_MARKER_CONTENT)
        except FileExistsError:
            # Another FileMem command initialized this directory concurrently.
            if (
                marker.is_symlink()
                or marker.read_text(encoding="utf-8") != STATE_MARKER_CONTENT
            ):
                raise FileMemError(
                    "FileMem state marker is invalid; refusing this directory."
                )


def _is_filemem_database(path: Path) -> bool:
    """Recognize a copied legacy state without creating or modifying its DB."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, timeout=1)
        try:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        finally:
            db.close()
        return (
            version in range(1, 18)
            and {"settings", "sources", "documents"} <= tables
        )
    except (OSError, sqlite3.DatabaseError, ValueError):
        return False


@contextmanager
def ownership(root: Path, name: str = "instance.lock", blocking: bool = False):
    prepare(root)
    import fcntl

    fd = os.open(root / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if not blocking or time.monotonic() >= deadline:
                    raise FileMemError(
                        "FileMem instance is busy; retry or inspect filemem status.",
                        "service_unavailable",
                        3,
                    ) from exc
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)


def token(root: Path) -> str:
    path = root / "owner.token"
    if path.is_symlink():
        raise FileMemError(
            "Owner credential must not be a symlink.", "permission_denied", 4
        )
    value = path.read_text().strip()
    if len(value) < 32 or not all(
        c.isascii() and (c.isalnum() or c in "-_") for c in value
    ):
        raise FileMemError(
            "Owner credential is invalid; do not reuse this instance until repaired.",
            "permission_denied",
            4,
        )
    return value


def rpc(
    root: Path, operation: str, args: dict | None = None, timeout: float | None = None
):
    # Protected AF_UNIX socket prevents leaking owner credentials to an
    # unrelated listener occupying port 8420. Same-user hostile code is out of scope.
    if timeout is None:
        timeout = 3660 if operation in {"ask", "recovery_resolve"} else 130
    if not root.exists() or not (root / "control.sock").exists():
        raise FileMemError("FileMem is stopped. Run filemem start.", "service_unavailable", 3)
    prepare(root)
    if (root / "control.sock").is_symlink():
        raise FileMemError("Unexpected control socket symlink.", "permission_denied", 4)
    try:
        transport = httpx.HTTPTransport(uds=str(root / "control.sock"))
        with httpx.Client(
            transport=transport,
            base_url="http://filemem.local",
            timeout=timeout,
            trust_env=False,
        ) as client:
            headers = {"Authorization": "Bearer " + token(root)}
            if operation == "ping" and not args:
                response = client.get("/api/v1/ping", headers=headers)
            else:
                response = client.post(
                    "/api/v1/rpc",
                    json={"operation": operation, "args": args or {}},
                    headers=headers,
                )
        payload = response.json()
    except (httpx.HTTPError, OSError, ValueError) as exc:
        # Name the failing stage: an unreachable socket, a dropped or timed-out
        # connection and a non-JSON reply need different diagnosis.
        raise FileMemError(
            "Cannot reach the protected FileMem control socket "
            f"({type(exc).__name__} during {operation}). Inspect status or restart.",
            "service_unavailable",
            3,
            details={"cause": type(exc).__name__, "operation": operation},
        ) from exc
    if response.is_error:
        error = payload.get("error", {})
        raise FileMemError(
            error.get("message", "Request rejected."),
            error.get("code", "request_error"),
            error.get("exit_code", 1),
            trace=error.get("trace"),
            details=error.get("details"),
        )
    return payload


def ready_status(root: Path):
    try:
        # Liveness must not scan the catalog or wait behind a processing tool.
        # Explicit status/readiness remains a separate application operation.
        return rpc(root, "ping", timeout=5)
    except FileMemError as exc:
        if exc.exit_code != 3:
            raise
        return None


def running(root: Path) -> bool:
    return ready_status(root) is not None


def start(root: Path):
    prepare(root)
    with ownership(root, "startup.lock", blocking=True):
        status = ready_status(root)
        if status is not None:
            return status
        # Don't launch a second process while an owner is still starting/stopping.
        try:
            with ownership(root):
                pass
        except FileMemError as exc:
            # An existing daemon owns the state but may still be completing
            # startup (or temporarily unable to answer a readiness probe).
            # Join that startup instead of surfacing "instance busy" to a
            # concurrent client or launching another daemon.
            if exc.code != "service_unavailable":
                raise
            deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                status = ready_status(root)
                if status is not None:
                    return status
                time.sleep(0.1)
            raise FileMemError(
                "An existing FileMem instance owns this state but did not become ready within "
                f"{STARTUP_TIMEOUT_SECONDS} seconds. Inspect its status and daemon.log; "
                "no second instance was started.",
                "service_unavailable",
                3,
            ) from exc
        log_fd = os.open(
            root / "daemon.log",
            os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW,
            0o600,
        )
        try:
            process = subprocess.Popen(
                [sys.executable, "-m", "filemem.interfaces.daemon", str(root)],
                stdin=subprocess.DEVNULL,
                stdout=log_fd,
                stderr=log_fd,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            os.close(log_fd)
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            status = ready_status(root)
            if status is not None:
                # Reap on interpreter shutdown only if the short-lived child exits.
                atexit.register(process.poll)
                return status
            if process.poll() is not None:
                raise FileMemError(
                    f"Service failed to start. Inspect {root / 'daemon.log'} (possible port conflict).",
                    "service_unavailable",
                    3,
                )
            time.sleep(0.1)
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            kill_tree(process)
        raise FileMemError(
            f"Service did not become ready within {STARTUP_TIMEOUT_SECONDS} seconds. Inspect {root / 'daemon.log'} or run filemem serve for foreground diagnostics.",
            "service_unavailable",
            3,
        )


def stop(root: Path):
    if not running(root):
        # A missing socket is not proof of no owner.
        with ownership(root):
            return {"service": "stopped"}
    rpc(root, "shutdown")
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        try:
            with ownership(root):
                return {"service": "stopped"}
        except FileMemError:
            time.sleep(0.1)
    raise FileMemError(
        "Shutdown is still in progress; retry status shortly.", "timeout", 5
    )


def offline(root: Path, operation: str, args: dict | None = None):
    """Only config/status use cases may open offline authority under the owner lock."""
    if operation not in {"config", "configure", "status", "policies"}:
        raise FileMemError("Unsupported offline operation.")
    with ownership(root):
        app = Application(root)
        try:
            return getattr(app, operation)(**(args or {}))
        finally:
            app.close()


def serve(root: Path, host: str = "127.0.0.1", port: int | None = None):
    import uvicorn
    from filemem.interfaces.api import create_api

    if host != "127.0.0.1":
        raise FileMemError("Only 127.0.0.1 binding is supported.", "permission_denied", 4)
    os.umask(0o077)
    with ownership(root):
        owner_path = root / "owner.token"
        if not owner_path.exists():
            fd = os.open(
                owner_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "w") as stream:
                stream.write(secrets.token_urlsafe(32))
        owner_token = token(root)
        application = Application(root)
        control = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        socket_path = root / "control.sock"
        bound_control = False
        stopped = None
        try:
            # Bind TCP first: an occupied port must not leave a seemingly ready control socket.
            configured_port = port or application.config()["server.port"]
            selected_port = configured_port
            tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                tcp.bind((host, selected_port))
            except OSError as exc:
                # The control plane is the per-state Unix socket.  A default
                # TCP port must therefore not make otherwise isolated states
                # mutually exclusive (parallel instances commonly share one
                # host).  Explicit `serve --port` remains strict; only the
                # configured default falls back to an OS-assigned loopback
                # port.
                if (port is not None or configured_port != DEFAULT_TCP_PORT
                        or exc.errno != errno.EADDRINUSE):
                    raise
                tcp.bind((host, 0))
                selected_port = int(tcp.getsockname()[1])
                with (root / "daemon.log").open("a", encoding="utf-8") as log:
                    log.write(
                        f"Configured TCP port {configured_port} was busy; using ephemeral port {selected_port}.\n"
                    )
            tcp.listen(32)
            if socket_path.exists():
                if not stat.S_ISSOCK(socket_path.lstat().st_mode):
                    raise FileMemError("Refusing to replace a non-socket control path.")
                socket_path.unlink()
            control.bind(str(socket_path))
            bound_control = True
            control.listen(32)
            api = create_api(application, owner_token, selected_port)
            config = uvicorn.Config(
                api,
                log_level="warning",
                access_log=False,
                timeout_graceful_shutdown=10,
                limit_concurrency=32,
            )

            class Server(uvicorn.Server):
                async def shutdown(self, sockets=None):
                    # Open answers would otherwise hold the shutdown until they finish.
                    application.cancel_all_runs()
                    await super().shutdown(sockets)

            server = Server(config)

            def shutdown():
                threading.Timer(
                    0.1, lambda: setattr(server, "should_exit", True)
                ).start()

            api.state.shutdown = shutdown
            # Model warmup is asynchronous, contains no corpus audio and never
            # delays API readiness. Pool diagnostics distinguish loading/error.
            from filemem.runs.action_costs import record_local_stage
            warmup_settings = application.config()
            application.asr_pool.warmup(warmup_settings, stage_recorder=lambda purpose:
                record_local_stage(application, purpose=purpose, settings=warmup_settings,
                                   detail={"stage": "warmup"}))
            with (
                RetentionWorker(application),
                IndexWorker(application),
                ReconcileWorker(application),
            ):
                server.run(sockets=[control, tcp])
                stopped = threading.Event()
                threading.Thread(target=_end_children, args=(stopped,), daemon=True).start()
        finally:
            control.close()
            tcp.close()
            if bound_control:
                socket_path.unlink(missing_ok=True)
            application.close()
            if stopped is not None:
                stopped.set()


def _end_children(stopped):
    """Stop parsers and decoders that outlast the grace period of a shutdown.

    The workers waiting for them would otherwise delay the exit by up to the
    time limit of the running file.
    """
    while not stopped.wait(SHUTDOWN_GRACE_SECONDS):
        kill_descendants()


def _exit(code):
    """End the daemon process even if a thread still waits for a provider.

    The state is closed by now; Python itself would wait for these threads.
    """
    deadline = time.monotonic() + SHUTDOWN_GRACE_SECONDS
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and not thread.daemon:
            thread.join(max(0, deadline - time.monotonic()))
    if any(t is not threading.current_thread() and not t.daemon for t in threading.enumerate()):
        kill_descendants()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    sys.exit(code)


if __name__ == "__main__":
    try:
        serve(absolute(sys.argv[1]))
        _exit(0)
    except (FileMemError, OSError) as error:
        print(f"FileMem startup failed: {error}", file=sys.stderr)
        sys.exit(1)
