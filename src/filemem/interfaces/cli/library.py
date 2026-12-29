"""Sources, indexing, catalog, search and derived-memory commands."""

import sys
from pathlib import Path
from typing import Optional
import typer
from rich.prompt import Confirm
from filemem.errors import FileMemError
from filemem.core.security import absolute
from filemem.interfaces.cli.common import app, call, guard, input_text, sources_app
from filemem.interfaces.cli.output import emit


@app.command()
@guard
def add(
    ctx: typer.Context,
    path: Path,
    wait: bool = typer.Option(
        False, "--wait", help="Wait for synchronous indexing instead of queuing."
    ),
    exclude: Optional[list[str]] = typer.Option(
        None, help="Source-relative glob; repeat to add more."
    ),
):
    """Authorize a root and queue text, DOCX and PDF text-layer indexing."""
    emit(
        ctx,
        call(ctx, "add", path=str(absolute(path)), excludes=exclude or [], wait=wait),
    )

@app.command("index")
@guard
def index_command(
    ctx: typer.Context,
    source_id: Optional[str] = typer.Argument(None),
    wait: bool = typer.Option(
        False, "--wait", help="Wait for synchronous indexing instead of queuing."
    ),
    path: Optional[list[str]] = typer.Option(
        None,
        "--path",
        help="Source-relative file or directory to reindex; repeat to add more.",
    ),
):
    """Reconcile registered sources with the files on disk now."""
    emit(
        ctx,
        call(
            ctx,
            "index" if wait else "schedule_index",
            source_id=source_id,
            paths=path or None,
        ),
    )

@app.command("timeline")
@guard
def timeline_command(
    ctx: typer.Context,
    source_id: Optional[str] = typer.Argument(None),
    start: Optional[str] = typer.Option(
        None, "--start", help="ISO-8601 lower bound (inclusive)."
    ),
    end: Optional[str] = typer.Option(
        None, "--end", help="ISO-8601 upper bound (inclusive)."
    ),
    limit: int = typer.Option(50, "--limit", help="Maximum events to return (1-500)."),
):
    """List deterministic timestamped events derived from indexed files."""
    emit(
        ctx,
        call(ctx, "timeline", source_id=source_id, start=start, end=end, limit=limit),
    )

@app.command("entities")
@guard
def entities_command(
    ctx: typer.Context,
    source_id: Optional[str] = typer.Argument(None),
    kind: Optional[str] = typer.Option(
        None, "--kind", help="Filter to one entity kind (for example email)."
    ),
    owner_only: bool = typer.Option(
        False, "--owner-only", help="Only mentions matching identity.owner."
    ),
    limit: int = typer.Option(50, "--limit", help="Maximum entities to return (1-500)."),
):
    """List deterministic entity mentions derived from indexed files."""
    emit(
        ctx,
        call(
            ctx,
            "entities",
            source_id=source_id,
            kind=kind,
            owner_only=owner_only,
            limit=limit,
        ),
    )

@app.command("aggregate")
@guard
def aggregate_command(
    ctx: typer.Context,
    source_id: Optional[str] = typer.Argument(None),
    group_by: str = typer.Option(
        "extension", "--group-by", help="extension, status, level or event_kind."
    ),
    metric: str = typer.Option(
        "count", "--metric", help="count or size_bytes (file groups)."
    ),
    limit: int = typer.Option(100, "--limit", help="Maximum groups to return (1-500)."),
):
    """Deterministic bounded aggregation over the local catalog and event map."""
    emit(
        ctx,
        call(
            ctx,
            "aggregate",
            source_id=source_id,
            group_by=group_by,
            metric=metric,
            limit=limit,
        ),
    )

@app.command("collect")
@guard
def collect_command(
    ctx: typer.Context,
    source_id: Optional[str] = typer.Argument(None),
    extension: Optional[str] = typer.Option(None, "--extension"),
    status: Optional[str] = typer.Option(None, "--status"),
    level: Optional[int] = typer.Option(None, "--level"),
    event_kind: Optional[str] = typer.Option(None, "--event-kind"),
    modified_after: Optional[str] = typer.Option(None, "--modified-after"),
    modified_before: Optional[str] = typer.Option(None, "--modified-before"),
    text: Optional[str] = typer.Option(None, "--text"),
    reduce: Optional[str] = typer.Option(None, "--reduce", help="sum, mean, min or max over size_bytes."),
    offset: int = typer.Option(0, "--offset", help="Page offset (0-10000)."),
    limit: int = typer.Option(50, "--limit", help="Page size (1-200)."),
    persist: bool = typer.Option(False, "--persist", help="Store the set durably for later reuse."),
    set_id: Optional[str] = typer.Option(None, "--set-id", help="Reuse a stored set by its id."),
):
    """Bounded deterministic evidence set over local index metadata."""
    emit(
        ctx,
        call(
            ctx,
            "collect",
            source_id=source_id,
            extension=extension,
            status=status,
            level=level,
            event_kind=event_kind,
            modified_after=modified_after,
            modified_before=modified_before,
            text=text,
            reduce=reduce,
            offset=offset,
            limit=limit,
            persist=persist,
            set_id=set_id,
        ),
    )

@app.command("usage")
@guard
def usage_command(
    ctx: typer.Context,
    source_id: Optional[str] = typer.Argument(None),
    operation: Optional[str] = typer.Option(
        None, "--operation", help="index, asr or vision."
    ),
    limit: int = typer.Option(50, "--limit", help="Maximum records to return (1-500)."),
):
    """Recorded indexing and model-call usage (time, tokens) for analysis."""
    emit(
        ctx,
        call(
            ctx,
            "usage",
            source_id=source_id,
            operation=operation,
            limit=limit,
        ),
    )

@app.command("image")
@guard
def image_command(
    ctx: typer.Context,
    source_id: str = typer.Argument(...),
    path: str = typer.Argument(...),
    question: Optional[str] = typer.Option(
        None, "--question", help="Optional question to focus the image observation."
    ),
    page: Optional[int] = typer.Option(
        None, "--page", help="PDF page to render and inspect (required for PDFs)."
    ),
):
    """Ask the configured vision model about one permitted image or PDF page (one bounded request)."""
    emit(
        ctx,
        call(ctx, "inspect_image", source_id=source_id, path=path, question=question, page=page),
    )

@app.command("gaps")
@guard
def gaps_command(
    ctx: typer.Context,
    query: str = typer.Argument(...),
    claim: str = typer.Option(
        "TEXT-VERBATIM",
        "--claim",
        help="Target claim type, e.g. EXIST, LOCATE, TEXT-VERBATIM, EVENT, SPEECH.",
    ),
    source_id: Optional[str] = typer.Option(
        None, "--source-id", help="Restrict the plan to one source."
    ),
    limit: int = typer.Option(10, "--limit", help="Maximum evidence hits to inspect (1-50)."),
):
    """Plan certification-driven escalation for an unmet claim (read-only)."""
    emit(
        ctx,
        call(
            ctx,
            "plan_escalation",
            query=query,
            claim_type=claim,
            source_id=source_id,
            limit=limit,
        ),
    )

@app.command()
@guard
def catalog(
    ctx: typer.Context,
    source_id: Optional[str] = typer.Option(None),
    limit: int = typer.Option(50, min=1, max=500),
):
    """Inspect live-valid file metadata and extraction coverage without a model."""
    emit(ctx, call(ctx, "catalog", source_id=source_id, limit=limit))

@app.command()
@guard
def remove(
    ctx: typer.Context, source_id: str, path: Optional[str] = typer.Option(None)
):
    """Revoke a source and dependent chat; does not purge stored bytes or originals."""
    emit(ctx, call(ctx, "remove", source_id=source_id, path=path))

@sources_app.command("show")
@guard
def source_show(ctx: typer.Context, source_id: str):
    emit(ctx, call(ctx, "source_rules", source_id=source_id))

@sources_app.command("exclude")
@guard
def source_exclude(ctx: typer.Context, source_id: str, path: str):
    emit(ctx, call(ctx, "exclude_source_path", source_id=source_id, path=path))

def source_review(ctx, source_id, yes):
    preview = call(ctx, "source_rules", source_id=source_id)
    emit(ctx, preview)
    if not yes:
        if not sys.stdin.isatty() or not Confirm.ask(
            "Expand local access? Remote source approval will be cleared; other denies still apply.",
            default=False,
        ):
            raise FileMemError("Not confirmed. Automation requires --yes.")
    return preview["revision"]

@sources_app.command("restore")
@guard
def source_restore(ctx: typer.Context, source_id: str, rule_id: str, yes: bool = False):
    revision = source_review(ctx, source_id, yes)
    emit(
        ctx,
        call(
            ctx,
            "restore_source_path",
            source_id=source_id,
            rule_id=rule_id,
            expected_revision=revision,
        ),
    )

@sources_app.command("activate")
@guard
def source_activate(ctx: typer.Context, source_id: str, yes: bool = False):
    revision = source_review(ctx, source_id, yes)
    emit(
        ctx,
        call(ctx, "activate_source", source_id=source_id, expected_revision=revision),
    )

@sources_app.command("list")
@guard
def sources_list(ctx: typer.Context):
    emit(ctx, call(ctx, "sources"))

@app.command()
@guard
def search(
    ctx: typer.Context,
    query: Optional[str] = typer.Argument(None),
    limit: int = typer.Option(5, min=1, max=20),
    stdin: bool = False,
    json_output: bool = typer.Option(False, "--json"),
):
    """Search live evidence without using a model."""
    emit(
        ctx,
        call(ctx, "search", query=input_text(query, stdin), limit=limit),
        json_output,
    )

@app.command("search-catalog")
@guard
def search_catalog(
    ctx: typer.Context,
    query: Optional[str] = typer.Argument(None),
    source_id: Optional[str] = typer.Option(None, "--source-id"),
    limit: int = typer.Option(20, min=1, max=100),
    offset: int = typer.Option(0, min=0, max=10000),
    stdin: bool = False,
    json_output: bool = typer.Option(False, "--json"),
):
    """Search indexed file/event metadata without reading content."""
    emit(
        ctx,
        call(
            ctx,
            "search_catalog",
            query=input_text(query, stdin),
            source_id=source_id,
            limit=limit,
            offset=offset,
        ),
        json_output,
    )
