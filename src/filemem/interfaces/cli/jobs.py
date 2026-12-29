"""Durable jobs and single-use retry approvals."""

import sys
import typer
from rich.prompt import Confirm
from filemem.errors import FileMemError
from filemem.interfaces.cli.common import call, guard, jobs_app, recovery_app
from filemem.interfaces.cli.output import emit


@jobs_app.command("list")
@guard
def jobs_list(ctx: typer.Context):
    emit(ctx, call(ctx, "job_list"))

@jobs_app.command("show")
@guard
def jobs_show(ctx: typer.Context, job_id: str):
    emit(ctx, call(ctx, "job_show", job_id=job_id))

@jobs_app.command("cancel")
@guard
def jobs_cancel(ctx: typer.Context, job_id: str):
    emit(ctx, call(ctx, "job_cancel", job_id=job_id))

@recovery_app.command("list")
@guard
def recovery_list(ctx: typer.Context):
    emit(ctx, call(ctx, "recovery_list"))

@recovery_app.command("show")
@guard
def recovery_show(ctx: typer.Context, decision_id: str):
    emit(ctx, call(ctx, "recovery_show", decision_id=decision_id))

@recovery_app.command("approve")
@guard
def recovery_approve(ctx: typer.Context, decision_id: str, yes: bool = False):
    emit(ctx, call(ctx, "recovery_show", decision_id=decision_id))
    if not yes and (
        not sys.stdin.isatty()
        or not Confirm.ask(
            "Execute the displayed recovery action with these total limits? Provider charges may be duplicated.",
            default=False,
        )
    ):
        raise FileMemError("Not confirmed. Automation requires --yes.")
    emit(ctx, call(ctx, "recovery_resolve", decision_id=decision_id, approve=True))

@recovery_app.command("decline")
@guard
def recovery_decline(ctx: typer.Context, decision_id: str):
    emit(ctx, call(ctx, "recovery_resolve", decision_id=decision_id, approve=False))
