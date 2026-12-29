"""Typer applications and the daemon-call helpers shared by every command."""

import functools
import sys
from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from filemem.interfaces import daemon
from filemem.errors import FileMemError
from filemem.interfaces.text import safe_text


app = typer.Typer(
    help="FileMem: local-file search, memory, and chat. Linux/WSL.",
    no_args_is_help=False,
)

config_app = typer.Typer(
    help="Configure models and managed settings.", invoke_without_command=True
)

sources_app = typer.Typer(help="Inspect registered sources.")

policies_app = typer.Typer(
    help="Inspect trusted memory, retrieval, and context policies."
)

eval_app = typer.Typer(
    help="Isolated evaluation; run may call configured providers."
)

memory_app = typer.Typer(help="Inspect or forget explicit owner memories.")

sessions_app = typer.Typer(help="Save, inspect and close owner chat sessions.")

jobs_app = typer.Typer(help="Inspect or cancel durable local ingestion jobs.")

recovery_app = typer.Typer(help="Review and resolve single-use retry approvals.")

permissions_app = typer.Typer(
    help="Inspect and restrict file access.", invoke_without_command=True
)

privacy_app = typer.Typer(
    help="Inspect or explicitly approve model disclosure.", invoke_without_command=True
)

app.add_typer(config_app, name="config")

app.add_typer(sources_app, name="sources")

app.add_typer(policies_app, name="policies")

app.add_typer(eval_app, name="eval")

app.add_typer(memory_app, name="memory")

app.add_typer(sessions_app, name="sessions")

app.add_typer(jobs_app, name="jobs")

app.add_typer(recovery_app, name="recovery")

app.add_typer(permissions_app, name="permissions")

app.add_typer(privacy_app, name="privacy")

def guard(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except FileMemError as exc:
            Console(stderr=True).print(f"FileMem: {safe_text(str(exc))}", markup=False)
            raise typer.Exit(exc.exit_code) from exc
        except OSError as exc:
            Console(stderr=True).print(
                f"FileMem: local I/O failed ({exc.__class__.__name__}). Check permissions and service status.",
                markup=False,
            )
            raise typer.Exit(1) from exc

    return wrapped

def root(ctx: typer.Context) -> Path:
    return ctx.find_root().obj["root"]

def call(ctx, method, **args):
    location = root(ctx)
    daemon.start(location)
    return daemon.rpc(location, method, args)

def config_call(ctx, operation, **args):
    location = root(ctx)
    if daemon.running(location):
        return daemon.rpc(location, operation, args)
    try:
        return daemon.offline(location, operation, args)
    except FileMemError as exc:
        if exc.code == "service_unavailable" and "busy" in str(exc).lower():
            raise FileMemError(
                "The FileMem state is owned by another process, but its control socket "
                "is not reachable from this execution context. Run this command where "
                "the local FileMem socket is accessible; offline access is unsafe while "
                "another process owns the state.",
                "service_unavailable",
                3,
            ) from exc
        raise

def input_text(value: Optional[str], stdin: bool) -> str:
    if stdin == (value is not None):
        raise FileMemError("Provide text OR --stdin, not both.")
    text = sys.stdin.read(4001) if stdin else value
    if not text or not text.strip() or len(text) > 4000:
        raise FileMemError("Text must contain 1–4000 characters.")
    return text.strip()
