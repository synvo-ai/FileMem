"""Daemon lifecycle and the interactive entry points (chat, TUI, MCP, web)."""

import sys
from pathlib import Path
from typing import Optional
import typer
from filemem import __version__
from filemem.interfaces import daemon
from filemem.errors import FileMemError
from filemem.core.security import absolute
from filemem.interfaces.cli.common import app, call, guard, root
from filemem.interfaces.cli.output import emit


@app.command("protocol")
def protocol(ctx: typer.Context):
    """Report machine-client protocol capabilities without starting the daemon."""
    emit(
        ctx,
        {
            "protocol_version": 1,
            "response_identity": "session_echo_v1",
            "compact_ask_json": "answer_citations_session",
        },
        True,
    )

@app.command()
@guard
def web(
    ctx: typer.Context,
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8080, min=1, max=65535),
    connections: Optional[Path] = typer.Option(None, help="Operator-owned connection registry JSON."),
    public_host: Optional[str] = typer.Option(None),
    ssl_certfile: Optional[str] = typer.Option(None),
    ssl_keyfile: Optional[str] = typer.Option(None),
    allow_insecure_http: bool = typer.Option(False, "--allow-insecure-http", help="Allow HTTP and all Host/Origin values; no public-host required. Token still required. Trusted networks only."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page in a browser on this desktop."),
):
    """Serve the owner web control center; does not start or stop daemons."""
    from filemem.interfaces.web import serve
    serve(root(ctx), host, port, connections, public_host, ssl_certfile, ssl_keyfile, allow_insecure_http, open_browser)

@app.callback(invoke_without_command=True)
@guard
def entry(
    ctx: typer.Context,
    home: Optional[Path] = typer.Option(
        None, "--home", help="Private state directory; alternatively FILEMEM_HOME."
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Machine-readable output; put before subcommand."
    ),
    version: bool = typer.Option(False, "--version", help="Show version."),
):
    ctx.obj = {
        "root": absolute(home) if home else daemon.state_root(),
        "json": json_output,
    }
    if version:
        typer.echo(__version__)
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        if not sys.stdin.isatty():
            typer.echo(ctx.get_help())
        else:
            from filemem.interfaces.cli.setup import needed, run_setup

            if needed(ctx):
                run_setup(ctx)
            chat(ctx)

@app.command()
@guard
def start(ctx: typer.Context):
    """Start/reuse the background service. No model is required for search."""
    emit(ctx, daemon.start(root(ctx)))

@app.command()
@guard
def stop(ctx: typer.Context):
    """Stop the service; ephemeral chat history is lost."""
    emit(ctx, daemon.stop(root(ctx)))

@app.command()
@guard
def restart(ctx: typer.Context):
    """Restart to apply port changes or the current shell's credentials."""
    daemon.stop(root(ctx))
    emit(ctx, daemon.start(root(ctx)))

@app.command()
@guard
def status(ctx: typer.Context, json_output: bool = typer.Option(False, "--json")):
    """Inspect readiness without starting the service."""
    if daemon.running(root(ctx)):
        emit(ctx, daemon.rpc(root(ctx), "status"), json_output)
    else:
        emit(
            ctx, {"service": "stopped", "state_directory": str(root(ctx))}, json_output
        )

@app.command()
@guard
def serve(
    ctx: typer.Context,
    host: str = "127.0.0.1",
    port: Optional[int] = typer.Option(None, min=1024, max=65535),
):
    """Run in foreground (normal users should use start)."""
    daemon.serve(root(ctx), host, port)

def chat(ctx):
    if sys.platform != "linux":
        raise FileMemError(
            "Full-screen FileMem currently supports Linux/WSL.", "unsupported", 6
        )
    if not sys.stdin.isatty():
        raise FileMemError(
            "Terminal chat needs a TTY; use filemem ask --stdin for scripts."
        )
    # Lazy import keeps noninteractive CLI commands independent of curses setup.
    from filemem.interfaces.tui import run_tui

    run_tui(root(ctx))

@app.command()
@guard
def tui(ctx: typer.Context):
    """Open full-screen streaming chat with an evidence sidebar."""
    chat(ctx)

@app.command()
@guard
def mcp(
    ctx: typer.Context,
    source: list[str] = typer.Option([], "--source", help="Offer only this source id; repeatable."),
    allow_write: bool = typer.Option(False, "--allow-write", help="Also let the client save and delete notes."),
):
    """Serve FileMem to another agent over MCP (stdio)."""
    if source and allow_write:
        raise FileMemError("Notes are not bound to a source; use --allow-write without --source.", "invalid_input", 2)
    from filemem.interfaces.mcp import serve

    serve(root(ctx), frozenset(source), allow_write)

@app.command()
@guard
def cancel(ctx: typer.Context, session: str):
    """Request cooperative cancellation for an active agent session."""
    emit(ctx, call(ctx, "cancel_run", session=session))

def main():
    app()
