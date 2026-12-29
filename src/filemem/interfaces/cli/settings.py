"""Configuration, permissions, privacy, policies and evaluation."""

import sys
from pathlib import Path
import typer
from rich.prompt import Confirm
from filemem.errors import FileMemError
from filemem.core.security import absolute
from filemem.interfaces.cli.common import call, config_app, config_call, eval_app, guard, permissions_app, policies_app, privacy_app, root
from filemem.interfaces.cli.output import emit
from filemem.interfaces.cli.setup import run_setup


@policies_app.command("list")
@guard
def policies_list(ctx: typer.Context):
    """Show built-in manifests and active strategies (no model calls)."""
    emit(ctx, config_call(ctx, "policies"))

@eval_app.command("run")
@guard
def eval_run(
    ctx: typer.Context,
    config: Path = typer.Option(..., "--config"),
    check: bool = typer.Option(False, "--check"),
    retry_interrupted: bool = typer.Option(False, "--retry-interrupted"),
    retry_judge_errors: bool = typer.Option(False, "--retry-judge-errors"),
):
    """Evaluate a YAML-configured corpus in isolated state; may incur model charges."""
    from filemem.evaluation.runner import check_config, run_eval

    if check:
        emit(ctx, check_config(config))
    else:
        emit(ctx, run_eval(config, retry_interrupted=retry_interrupted,
                           retry_judge_errors=retry_judge_errors,
                           progress=lambda message: typer.echo(message, err=True)))

@config_app.callback(invoke_without_command=True)
@guard
def config(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        run_setup(ctx)

@config_app.command("show")
@guard
def config_show(ctx: typer.Context):
    emit(ctx, config_call(ctx, "config"))

@config_app.command("get")
@guard
def config_get(ctx: typer.Context, key: str):
    settings = config_call(ctx, "config")
    if key not in settings:
        raise FileMemError("Unknown setting.")
    emit(ctx, {key: settings[key]})

@config_app.command("set")
@guard
def config_set(ctx: typer.Context, key: str, value: str):
    emit(ctx, config_call(ctx, "configure", values={key: value}))

@config_app.command("path")
def config_path(ctx: typer.Context):
    typer.echo(str(root(ctx) / "state.sqlite3"))

@permissions_app.callback(invoke_without_command=True)
@guard
def permissions(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        emit(ctx, call(ctx, "permissions"))

@permissions_app.command("list")
@guard
def permissions_list(ctx: typer.Context):
    emit(ctx, call(ctx, "permissions"))

@permissions_app.command("deny")
@guard
def permissions_deny(ctx: typer.Context, path: Path):
    """Deny a subtree immediately. There is no command that removes a deny."""
    emit(ctx, call(ctx, "deny", path=str(absolute(path))))

@permissions_app.command("check")
@guard
def permissions_check(ctx: typer.Context, path: Path):
    emit(ctx, call(ctx, "check", path=str(absolute(path))))

@privacy_app.callback(invoke_without_command=True)
@guard
def privacy(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        emit(ctx, call(ctx, "privacy"))

@privacy_app.command("local-only")
@guard
def privacy_local(ctx: typer.Context):
    """Revoke every remote disclosure approval, including in-flight publication."""
    emit(ctx, call(ctx, "privacy", local_only=True))

@privacy_app.command("approve-asr")
@guard
def privacy_approve_asr(ctx: typer.Context, source_id: str, yes: bool = typer.Option(False, "--yes")):
    """Approve raw speech-clip uploads for one source and the current ASR model."""
    settings = call(ctx, "audio_privacy")
    message = (f"Allow raw audio clips from {source_id} (including future files) to {settings['endpoint']} "
               f"using ASR model {settings['model']}? Provider retention is outside FileMem's control; reindexing may repeat charges.")
    if not yes and (not sys.stdin.isatty() or not Confirm.ask(message, default=False)):
        raise FileMemError("ASR approval cancelled. Automation requires explicit --yes.", "permission_denied", 4)
    emit(ctx, call(ctx, "audio_privacy", source_id=source_id, approve=True,
                   expected_destination=settings["endpoint"], expected_model=settings["model"]))

@privacy_app.command("revoke-asr")
@guard
def privacy_revoke_asr(ctx: typer.Context, source_id: str):
    """Revoke one source's raw-audio ASR grant; originals are unchanged."""
    emit(ctx, call(ctx, "audio_privacy", source_id=source_id, revoke=True))

@privacy_app.command("approve-vision")
@guard
def privacy_approve_vision(ctx: typer.Context, source_id: str, yes: bool = typer.Option(False, "--yes")):
    """Approve image uploads to a non-local vision endpoint for one source."""
    settings = call(ctx, "vision_privacy")
    message = (f"Allow images from {source_id} (including future files) to {settings['endpoint']} "
               f"using vision model {settings['model']}? Provider retention is outside FileMem's control; reindexing or repeated inspection may repeat charges.")
    if not yes and (not sys.stdin.isatty() or not Confirm.ask(message, default=False)):
        raise FileMemError("Vision approval cancelled. Automation requires explicit --yes.", "permission_denied", 4)
    emit(ctx, call(ctx, "vision_privacy", source_id=source_id, approve=True,
                   expected_destination=settings["endpoint"], expected_model=settings["model"]))

@privacy_app.command("revoke-vision")
@guard
def privacy_revoke_vision(ctx: typer.Context, source_id: str):
    """Revoke one source's image-upload vision grant; originals are unchanged."""
    emit(ctx, call(ctx, "vision_privacy", source_id=source_id, revoke=True))

@privacy_app.command("approve")
@guard
def privacy_approve(
    ctx: typer.Context, subject: str, yes: bool = typer.Option(False, "--yes")
):
    """Approve queries, memories, or one source ID for the configured destination."""
    settings = call(ctx, "privacy")
    message = f"Allow {subject} to be sent for answering to {settings['endpoint']}? Provider retention is outside FileMem's control."
    if not yes and (not sys.stdin.isatty() or not Confirm.ask(message, default=False)):
        raise FileMemError(
            "Disclosure approval cancelled. Automation requires explicit --yes.",
            "permission_denied",
            4,
        )
    emit(
        ctx,
        call(
            ctx, "privacy", approve=subject, expected_destination=settings["endpoint"]
        ),
    )
