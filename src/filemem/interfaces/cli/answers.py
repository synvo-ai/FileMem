"""Asking questions, owner notes and saved sessions."""

import json
import sys
from typing import Optional
import typer
from rich.prompt import Confirm
from filemem.errors import FileMemError
from filemem.interfaces.cli.common import app, call, guard, input_text, memory_app, sessions_app
from filemem.interfaces.cli.output import emit


@app.command()
@guard
def ask(
    ctx: typer.Context,
    question: Optional[str] = typer.Argument(None),
    stdin: bool = False,
    session: Optional[str] = None,
    json_output: bool = typer.Option(False, "--json"),
    trace: bool = typer.Option(
        False,
        "--trace",
        help="Include the tool-call trace (names, bounded arguments, outcomes; no file content), also on failure.",
    ),
    trace_content: bool = typer.Option(
        False,
        "--trace-content",
        help="With --trace, include bounded model messages, outputs and tool results. Treat output as private source content.",
    ),
):
    """Answer using the configured model and retrieved evidence."""
    args = {"question": input_text(question, stdin), "session": session}
    if trace or trace_content:
        args["trace"] = True
    if trace_content:
        args["trace_content"] = True
    try:
        result = call(ctx, "ask", **args)
    except FileMemError as exc:
        protocol = (exc.details or {}).get("protocol_trace")
        if exc.trace is not None or (protocol is not None and (json_output or ctx.find_root().obj["json"])):
            typer.echo(
                json.dumps(
                    {"error": {"code": exc.code, "message": str(exc)},
                     **({"trace": exc.trace} if trace or trace_content else {}),
                     **({"protocol_trace": protocol} if protocol is not None else {})},
                    ensure_ascii=False,
                )
            )
        raise
    if json_output or ctx.find_root().obj["json"]:
        # Keep ordinary JSON compact; explicit traces also carry bounded run
        # accounting and publication status, never claim/source payloads.
        diagnostics = {}
        if trace or trace_content:
            diagnostics = {key: result[key] for key in
                           ("status", "outcome", "failure_class") if key in result}
            if isinstance(result.get("agent"), dict):
                diagnostics["agent"] = {key: result["agent"][key] for key in
                    ("strategy", "model_steps", "tool_calls", "support_verification_calls",
                     "claim_continuations", "model_retries", "finalization_reserve_used")
                    if key in result["agent"]}
            if isinstance(result.get("admissibility"), dict):
                diagnostics["admissibility"] = {key: result["admissibility"][key] for key in
                    ("status", "reason", "complete", "verifier") if key in result["admissibility"]}
        result = {
            **diagnostics,
            **({"protocol_trace": result["protocol_trace"]} if "protocol_trace" in result else {}),
            "answer": result["answer"],
            "citations": [
                {**{key: citation[key] for key in ("path", "label", "start_line", "end_line")},
                 **({"kind": "metadata", "locator": citation["locator"],
                     "start_line": None, "end_line": None}
                    if citation.get("kind") == "metadata" else {})}
                for citation in result["citations"]
            ],
            # Preserve the caller-supplied identity for machine clients.
            **({"session": result["session"]} if result.get("session") is not None else {}),
            **({"trace": result["trace"]} if "trace" in result else {}),
        }
    elif "trace" in result:
        emit(ctx, result, json_output)
        typer.echo(json.dumps(result["trace"], ensure_ascii=False, indent=2))
        return
    emit(ctx, result, json_output)

@app.command()
@guard
def remember(
    ctx: typer.Context,
    text: Optional[str] = typer.Argument(None),
    kind: str = "note",
    stdin: bool = False,
):
    """Store an explicit owner note, fact, or preference; no auto memory promotion."""
    emit(ctx, call(ctx, "remember", text=input_text(text, stdin), kind=kind))

@memory_app.command("list")
@guard
def memory_list(ctx: typer.Context):
    emit(ctx, call(ctx, "memories"))

@sessions_app.command("list")
@guard
def sessions_list(ctx: typer.Context):
    emit(ctx, call(ctx, "session_list"))

@sessions_app.command("show")
@guard
def sessions_show(ctx: typer.Context, session_id: str):
    emit(ctx, call(ctx, "session_show", session_id=session_id))

@sessions_app.command("save")
@guard
def sessions_save(ctx: typer.Context, session_id: str, yes: bool = False):
    if not yes and (
        not sys.stdin.isatty()
        or not Confirm.ask(
            "Persist this conversation and its evidence dependencies in local state?",
            default=False,
        )
    ):
        raise FileMemError("Saving needs explicit confirmation or --yes.")
    emit(ctx, call(ctx, "session_save", session_id=session_id))

@sessions_app.command("close")
@guard
def sessions_close(ctx: typer.Context, session_id: str):
    emit(ctx, call(ctx, "session_close", session_id=session_id))

@sessions_app.command("delete")
@guard
def sessions_delete(ctx: typer.Context, session_id: str, yes: bool = False):
    if not yes and (
        not sys.stdin.isatty()
        or not Confirm.ask(
            "Delete this saved conversation (not forensic erasure)?", default=False
        )
    ):
        raise FileMemError("Deletion needs explicit confirmation or --yes.")
    emit(ctx, call(ctx, "session_close", session_id=session_id, delete=True))

@memory_app.command("forget")
@guard
def memory_forget(ctx: typer.Context, memory_id: str):
    """Forget an assertion and invalidate chat history (not forensic erasure)."""
    emit(ctx, call(ctx, "forget", memory_id=memory_id))
