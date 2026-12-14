"""Command-line interface for EvidenceLens."""

from __future__ import annotations

import json
import platform
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Annotated, Never

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from evidencelens import __version__
from evidencelens.answer import AnswerService
from evidencelens.config import Settings, load_settings
from evidencelens.errors import EvidenceLensError, IngestionError
from evidencelens.evaluate import (
    ANSWER_CONFIGS,
    DEFAULT_CONFIGS,
    AnswerConfig,
    LLMJudge,
    dataset_stats,
    evaluate_answer_matrix,
    evaluate_verifier,
    load_claim_dataset,
    load_dataset,
    run_ablation,
    validate_dataset_against_corpus,
)
from evidencelens.generate.cache import CachingLLM
from evidencelens.generate.llm import LLM, OpenAICompatibleLLM
from evidencelens.generate.profiles import get_profile
from evidencelens.index import FastEmbedEmbedder, Indexer, search_dense, search_lexical
from evidencelens.index.ann import maybe_build_ann_index
from evidencelens.index.generations import active_generation, collect_garbage
from evidencelens.ingest import Ingestor
from evidencelens.jobs import STATUSES, enqueue, list_jobs
from evidencelens.logging import configure_logging
from evidencelens.reason import ConversationStore, HeuristicPlanner, LLMPlanner, QueryPlanner
from evidencelens.retrieve import CrossEncoderReranker, HybridRetriever
from evidencelens.store.collections import lookup_collection_id
from evidencelens.store.database import Database
from evidencelens.store.maintenance import prune
from evidencelens.store.migrations import LATEST_SCHEMA_VERSION
from evidencelens.tracing import find_trace_ids, list_traces, load_trace
from evidencelens.verify import VerificationMode
from evidencelens.verify.support import LLMClaimVerifier
from evidencelens.worker import build_handlers, run_forever

app = typer.Typer(
    name="evidencelens",
    help="Local-first, evidence-centric research intelligence over your documents.",
    no_args_is_help=True,
    add_completion=False,
)
db_app = typer.Typer(help="Database lifecycle commands.", no_args_is_help=True)
app.add_typer(db_app, name="db")
docs_app = typer.Typer(help="Inspect ingested documents.", no_args_is_help=True)
app.add_typer(docs_app, name="docs")
trace_app = typer.Typer(help="Inspect recorded query traces.", no_args_is_help=True)
app.add_typer(trace_app, name="trace")
jobs_app = typer.Typer(help="Background job commands.", no_args_is_help=True)
app.add_typer(jobs_app, name="jobs")
eval_app = typer.Typer(help="Evaluation and ablation commands.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")

console = Console()
err_console = Console(stderr=True)


def _fail(message: str, code: int = 1) -> Never:
    err_console.print(f"[red]error:[/red] {message}")
    raise typer.Exit(code=code)


def _settings(ctx: typer.Context) -> Settings:
    settings = ctx.obj
    if not isinstance(settings, Settings):
        _fail("internal error: settings were not initialised", code=70)
    return settings


def _resolve_document_ids(database: Database, prefixes: list[str]) -> list[str]:
    resolved: list[str] = []
    with database.session() as conn:
        for prefix in prefixes:
            rows = conn.execute(
                "SELECT id FROM documents WHERE id LIKE ?", (f"{prefix}%",)
            ).fetchall()
            if not rows:
                _fail(f"document not found: {prefix}")
            if len(rows) > 1:
                _fail(f"ambiguous document id prefix: {prefix}")
            resolved.append(str(rows[0]["id"]))
    return resolved


def _collection_id(database: Database, name: str | None) -> str | None:
    if name is None:
        return None
    with database.session() as conn:
        resolved = lookup_collection_id(conn, name)
    if resolved is None:
        _fail(f"collection not found: {name}")
    return resolved


def _llm(settings: Settings) -> OpenAICompatibleLLM:
    if settings.llm_api_key is None and settings.llm_base_url is None:
        _fail(
            "no LLM configured; set EVIDENCELENS_LLM_API_KEY"
            " (or EVIDENCELENS_LLM_BASE_URL for a local server)"
        )
    try:
        profile = get_profile(settings.llm_profile)
    except EvidenceLensError as exc:
        _fail(str(exc))
    return OpenAICompatibleLLM(
        model=settings.llm_model,
        base_url=settings.llm_base_url or "https://api.openai.com/v1",
        api_key=settings.llm_api_key,
        profile=profile,
    )


def _fts5_available() -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE probe USING fts5(content)")
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


def _is_writable(path: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=path):
            return True
    except OSError:
        return False


def _nearest_existing_parent(path: Path) -> Path | None:
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return None


def _show_version(value: bool) -> None:
    if value:
        console.print(f"evidencelens {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    ctx: typer.Context,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override the data directory.")
    ] = None,
    log_level: Annotated[
        str | None, typer.Option("--log-level", help="Override the log level.")
    ] = None,
    json_logs: Annotated[
        bool, typer.Option("--json-logs", help="Emit structured JSON log lines.")
    ] = False,
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Global options shared by every command."""
    del show_version  # handled by the eager callback
    overrides: dict[str, object] = {}
    if data_dir is not None:
        overrides["data_dir"] = data_dir
    if log_level is not None:
        overrides["log_level"] = log_level
    try:
        settings = load_settings(**overrides)
    except EvidenceLensError as exc:
        _fail(str(exc), code=2)
    configure_logging(settings.log_level, json_output=json_logs)
    ctx.obj = settings


@app.command()
def version() -> None:
    """Print the EvidenceLens version."""
    console.print(f"evidencelens {__version__}")


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check the local environment and configuration."""
    settings = _settings(ctx)
    table = Table(title="EvidenceLens environment")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Detail")

    failures = 0

    def add(name: str, ok: bool, detail: str, *, critical: bool = True) -> None:
        nonlocal failures
        table.add_row(name, "[green]ok[/green]" if ok else "[red]fail[/red]", detail)
        if not ok and critical:
            failures += 1

    python_ok = (3, 12) <= sys.version_info[:2] < (3, 14)
    add("python", python_ok, platform.python_version())

    add("sqlite", True, sqlite3.sqlite_version)

    fts5 = _fts5_available()
    add("fts5", fts5, "available" if fts5 else "this SQLite build lacks FTS5")

    data_dir = settings.data_dir
    if data_dir.exists():
        writable = _is_writable(data_dir)
        add("data dir", writable, f"{data_dir} ({'writable' if writable else 'not writable'})")
    else:
        parent = _nearest_existing_parent(data_dir)
        creatable = parent is not None and _is_writable(parent)
        detail = f"{data_dir} (will be created)" if creatable else f"cannot create {data_dir}"
        add("data dir", creatable, detail)

    anchor = _nearest_existing_parent(data_dir)
    if anchor is not None:
        free = shutil.disk_usage(anchor).free
        add(
            "disk",
            free >= 1024**3,
            f"{free / (1024**3):.1f} GB free at {anchor}",
            critical=False,
        )

    database = Database(settings.database_path)
    if database.exists():
        try:
            current = database.schema_version()
        except EvidenceLensError as exc:
            add("database", False, str(exc))
        else:
            up_to_date = current == LATEST_SCHEMA_VERSION
            if up_to_date:
                add("database", True, f"{database.path} (schema v{current})")
            else:
                add(
                    "database",
                    False,
                    f"schema v{current}, latest v{LATEST_SCHEMA_VERSION};"
                    " run 'evidencelens db init'",
                )
    else:
        add(
            "database",
            True,
            f"not initialised ({database.path}); run 'evidencelens db init'",
            critical=False,
        )

    add("embedding model", True, settings.embedding_model)
    add("reranker model", True, settings.reranker_model)
    key_state = "api key set" if settings.llm_api_key is not None else "no api key"
    add("generation", True, f"{settings.llm_provider}/{settings.llm_model} ({key_state})")

    config_file = Path("evidencelens.toml")
    if config_file.exists():
        add("config file", True, str(config_file.resolve()))

    console.print(table)
    if failures:
        raise typer.Exit(code=1)


@app.command()
def add(
    ctx: typer.Context,
    paths: Annotated[list[Path], typer.Argument(help="Files to ingest (PDF, Markdown, text).")],
    collection: Annotated[
        str, typer.Option("--collection", "-c", help="Collection name.")
    ] = "default",
    queue: Annotated[
        bool,
        typer.Option("--queue", help="Queue ingestion for the worker instead of running it now."),
    ] = False,
) -> None:
    """Ingest documents into the library."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")

    if queue:
        for path in paths:
            job_id = enqueue(database, "ingest", {"path": str(path), "collection": collection})
            console.print(f"queued {job_id} for {path}")
        return

    ingestor = Ingestor(database, collection=collection)
    failures = 0
    for path in paths:
        try:
            result = ingestor.ingest_path(path, max_bytes=settings.max_document_bytes)
        except IngestionError as exc:
            err_console.print(f"[red]error:[/red] {path}: {exc}")
            failures += 1
            continue
        state = "unchanged" if result.skipped else "ingested"
        color = "yellow" if result.skipped else "green"
        console.print(
            f"[{color}]{state}[/{color}] {path} -> {result.document_id}"
            f" ({result.sections} sections)"
        )
    if failures:
        raise typer.Exit(code=1)


@app.command()
def index(
    ctx: typer.Context,
    document_ids: Annotated[
        list[str] | None,
        typer.Argument(help="Document ids (or prefixes); all documents when omitted."),
    ] = None,
    no_embeddings: Annotated[
        bool, typer.Option("--no-embeddings", help="Build only the lexical index.")
    ] = False,
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="Rebuild the whole corpus in a new embedding generation."),
    ] = False,
    no_ann: Annotated[
        bool, typer.Option("--no-ann", help="Skip building the ANN index artifact.")
    ] = False,
    queue: Annotated[
        bool, typer.Option("--queue", help="Queue indexing for the worker instead of running it.")
    ] = False,
) -> None:
    """Chunk and index documents for retrieval."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")
    if rebuild and document_ids:
        _fail("--rebuild indexes the whole corpus; omit document ids")
    if queue:
        if no_embeddings:
            _fail("--queue cannot be combined with --no-embeddings")
        resolved = _resolve_document_ids(database, document_ids) if document_ids else None
        job_id = enqueue(database, "index", {"document_ids": resolved, "rebuild": rebuild})
        console.print(f"queued {job_id}")
        return

    embedder = None if no_embeddings else FastEmbedEmbedder(settings.embedding_model)
    indexer = Indexer(database, embedder, target_tokens=settings.chunk_target_tokens)
    ann_path = None
    try:
        if document_ids:
            ids = _resolve_document_ids(database, document_ids)
            results = [indexer.index_document(document_id) for document_id in ids]
        else:
            results = indexer.index_all(rebuild=rebuild)
            if not no_embeddings and not no_ann:
                ann_path = maybe_build_ann_index(database, min_units=settings.ann_min_units)
    except EvidenceLensError as exc:
        _fail(str(exc))

    if not results:
        console.print("no documents to index")
        return
    for result in results:
        generation = f" generation={result.generation_id[:12]}" if result.generation_id else ""
        console.print(
            f"indexed {result.document_id}: {result.units} units"
            f" ({result.embedded} embedded, {result.reused} reused){generation}"
        )
    if ann_path is not None:
        console.print(f"ann index: {ann_path}")


@app.command()
def search(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="Search query.")],
    mode: Annotated[str, typer.Option("--mode", help="lexical or dense.")] = "lexical",
    limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 5,
    collection: Annotated[
        str | None, typer.Option("--collection", "-c", help="Restrict to a collection.")
    ] = None,
) -> None:
    """Search indexed units (a low-level view of the retrieval layer)."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")

    collection_id = _collection_id(database, collection)
    try:
        if mode == "lexical":
            hits = search_lexical(database, query, limit, collection_id=collection_id)
        elif mode == "dense":
            hits = search_dense(
                database,
                FastEmbedEmbedder(settings.embedding_model),
                query,
                limit,
                collection_id=collection_id,
            )
        else:
            _fail("mode must be 'lexical' or 'dense'")
    except EvidenceLensError as exc:
        _fail(str(exc))

    if not hits:
        console.print("no matches")
        return

    table = Table(title=f"Search: {query} ({mode})")
    table.add_column("score", justify="right")
    table.add_column("unit")
    table.add_column("breadcrumb")
    table.add_column("text")
    for hit in hits:
        table.add_row(
            f"{hit.score:.3f}",
            hit.unit_id[:12],
            escape(hit.breadcrumb),
            escape(hit.text[:120]),
        )
    console.print(table)


@app.command()
def ask(
    ctx: typer.Context,
    question: Annotated[str, typer.Argument(help="Question to answer from the corpus.")],
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1, max=50)] = 8,
    no_rerank: Annotated[
        bool, typer.Option("--no-rerank", help="Skip cross-encoder reranking.")
    ] = False,
    show_evidence: Annotated[
        bool, typer.Option("--show-evidence", help="Print the selected evidence.")
    ] = False,
    context_budget: Annotated[
        int, typer.Option("--context-budget", min=256, help="Evidence token budget.")
    ] = 3000,
    planner_mode: Annotated[
        str, typer.Option("--planner", help="Query planner: heuristic or llm.")
    ] = "heuristic",
    no_mmr: Annotated[
        bool, typer.Option("--no-mmr", help="Disable MMR diversity selection.")
    ] = False,
    verification_mode: Annotated[
        str, typer.Option("--verification", help="Claim verification: off, basic or strict.")
    ] = "basic",
    min_support: Annotated[
        float,
        typer.Option("--min-support", min=0.0, max=1.0, help="Abstention support threshold."),
    ] = 0.6,
    use_cache: Annotated[
        bool, typer.Option("--cache", help="Cache LLM responses in the local database.")
    ] = False,
    no_expand: Annotated[
        bool, typer.Option("--no-expand", help="Disable neighbor context expansion.")
    ] = False,
    no_multi_hop: Annotated[
        bool, typer.Option("--no-multi-hop", help="Disable dependent multi-hop retrieval.")
    ] = False,
    no_map_reduce: Annotated[
        bool,
        typer.Option(
            "--no-map-reduce",
            help="Disable map-reduce synthesis for aggregative questions.",
        ),
    ] = False,
    conversation: Annotated[
        str | None,
        typer.Option("--conversation", help="Conversation id for follow-up questions."),
    ] = None,
    new_conversation: Annotated[
        bool, typer.Option("--new-conversation", help="Start a new conversation.")
    ] = False,
    collection: Annotated[
        str | None, typer.Option("--collection", "-c", help="Restrict to a collection.")
    ] = None,
) -> None:
    """Answer a question with citations and a recorded trace."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")

    conversation_id = conversation
    if new_conversation:
        conversation_id = ConversationStore(database).create()

    collection_id = _collection_id(database, collection)
    try:
        verification = VerificationMode(verification_mode)
    except ValueError:
        _fail("verification must be 'off', 'basic' or 'strict'")

    llm: LLM = _llm(settings)
    if use_cache:
        llm = CachingLLM(llm, database)
    planner: QueryPlanner
    if planner_mode == "heuristic":
        planner = HeuristicPlanner()
    elif planner_mode == "llm":
        planner = LLMPlanner(llm)
    else:
        _fail("planner must be 'heuristic' or 'llm'")

    retriever = HybridRetriever(
        database,
        FastEmbedEmbedder(settings.embedding_model),
        None if no_rerank else CrossEncoderReranker(settings.reranker_model),
    )
    service = AnswerService(
        database,
        retriever,
        llm,
        planner=planner,
        use_mmr=not no_mmr,
        expand_context=not no_expand,
        multi_hop=not no_multi_hop,
        map_reduce=not no_map_reduce,
        verification=verification,
        min_support_ratio=min_support,
        context_budget_tokens=context_budget,
    )
    try:
        result = service.answer(
            question,
            top_k=top_k,
            collection_id=collection_id,
            conversation_id=conversation_id,
        )
    except EvidenceLensError as exc:
        _fail(str(exc))

    console.print(result.answer)
    if show_evidence and result.evidence:
        table = Table(title="Evidence")
        table.add_column("id")
        table.add_column("score", justify="right")
        table.add_column("breadcrumb")
        table.add_column("text")
        for item in result.evidence:
            table.add_row(
                item.id,
                f"{item.score:.3f}",
                escape(item.breadcrumb),
                escape(item.text[:120]),
            )
        console.print(table)
    if result.verification is not None:
        report = result.verification
        console.print(
            f"[dim]support tier: {report.support_tier.value}"
            f"  support: {report.supported}/{len(report.assessments)}"
            f"  contradictions: {len(report.conflicts)}"
            f"  attribution errors: {len(report.attribution_errors)}[/dim]"
        )
    if result.invalid_citations:
        console.print(
            f"[yellow]warning:[/yellow] citations not in evidence:"
            f" {', '.join(result.invalid_citations)}"
        )
    console.print(f"[dim]trace: {result.trace_id}[/dim]")
    if conversation_id:
        console.print(f"[dim]conversation: {conversation_id}[/dim]")


@docs_app.command("list")
def docs_list(ctx: typer.Context) -> None:
    """List ingested documents."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        console.print("no documents yet; run 'evidencelens db init' and 'evidencelens add FILE'")
        return

    with database.session() as conn:
        rows = conn.execute(
            "SELECT d.id, d.title, d.format, d.source_uri,"
            " (SELECT COUNT(*) FROM sections s WHERE s.document_id = d.id) AS sections"
            " FROM documents d ORDER BY d.ingested_at"
        ).fetchall()

    if not rows:
        console.print("no documents ingested yet")
        return

    table = Table(title="Documents")
    table.add_column("id")
    table.add_column("title")
    table.add_column("format")
    table.add_column("sections", justify="right")
    table.add_column("source")
    for row in rows:
        table.add_row(
            str(row["id"])[:12],
            escape(str(row["title"] or "")),
            str(row["format"]),
            str(row["sections"]),
            escape(str(row["source_uri"])),
        )
    console.print(table)


@docs_app.command("show")
def docs_show(
    ctx: typer.Context,
    document_id: Annotated[str, typer.Argument(help="Document id or unique id prefix.")],
) -> None:
    """Show the section tree of a document."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")

    with database.session() as conn:
        rows = conn.execute(
            "SELECT id, title, format, length(content) AS length FROM documents WHERE id LIKE ?",
            (f"{document_id}%",),
        ).fetchall()
        if not rows:
            _fail(f"document not found: {document_id}")
        if len(rows) > 1:
            _fail(f"ambiguous document id prefix: {document_id}")
        document = rows[0]
        sections = conn.execute(
            "SELECT level, path, char_start, char_end, page_start, page_end"
            " FROM sections WHERE document_id = ? ORDER BY char_start, level",
            (document["id"],),
        ).fetchall()

    console.print(
        f"[bold]{escape(str(document['title'] or document['id']))}[/bold]"
        f" ({document['format']}, {document['length']} chars)"
    )
    for section in sections:
        indent = "  " * int(section["level"])
        pages = ""
        if section["page_start"] is not None:
            pages = f" pp.{section['page_start']}-{section['page_end']}"
        line = f"{indent}{section['path']}  [{section['char_start']}:{section['char_end']}]{pages}"
        console.print(escape(line), highlight=False)


@trace_app.command("list")
def trace_list(
    ctx: typer.Context,
    limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 20,
) -> None:
    """List recent query traces."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        console.print("no traces yet")
        return
    traces = list_traces(database, limit=limit)
    if not traces:
        console.print("no traces yet")
        return

    table = Table(title="Query traces")
    table.add_column("id")
    table.add_column("status")
    table.add_column("question")
    table.add_column("created")
    table.add_column("ms", justify="right")
    for trace in traces:
        table.add_row(
            trace.id[:12],
            trace.status,
            escape(trace.question[:60]),
            trace.created_at[:19],
            str(trace.duration_ms) if trace.duration_ms is not None else "-",
        )
    console.print(table)


@trace_app.command("show")
def trace_show(
    ctx: typer.Context,
    trace_id: Annotated[str, typer.Argument(help="Trace id or unique id prefix.")],
) -> None:
    """Show every recorded stage of one query trace."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")

    matches = find_trace_ids(database, trace_id)
    if not matches:
        _fail(f"trace not found: {trace_id}")
    if len(matches) > 1:
        _fail(f"ambiguous trace id prefix: {trace_id}")
    trace = load_trace(database, matches[0])
    if trace is None:
        _fail(f"trace not found: {trace_id}")

    console.print(f"[bold]{escape(trace.question)}[/bold]")
    console.print(f"status: {trace.status.value}   id: {trace.id}")
    if trace.answer:
        console.print(Panel(escape(trace.answer), title="Answer"))

    if trace.stages:
        table = Table(title="Stages")
        table.add_column("stage")
        table.add_column("ms", justify="right")
        table.add_column("data")
        for stage in trace.stages:
            data = json.dumps(stage.data, ensure_ascii=False, default=str)
            if len(data) > 240:
                data = f"{data[:240]}..."
            table.add_row(stage.name, f"{stage.duration_ms:.1f}", escape(data))
        console.print(table)


@eval_app.command("run")
def eval_run(
    ctx: typer.Context,
    dataset_path: Annotated[Path, typer.Argument(help="Gold dataset JSON file.")],
    k: Annotated[int, typer.Option("--k", min=1, max=100)] = 10,
    configs: Annotated[
        str, typer.Option("--configs", help="Comma-separated configuration names.")
    ] = "lexical,dense,hybrid,hybrid+rerank",
    candidate_k: Annotated[int, typer.Option("--candidate-k", min=5)] = 50,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Directory for JSON and Markdown reports."),
    ] = None,
    allow_heldout: Annotated[
        bool,
        typer.Option(
            "--allow-heldout",
            help="Permit running the held-out split (release decisions only).",
        ),
    ] = False,
) -> None:
    """Run a retrieval ablation over a gold dataset."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")

    try:
        dataset = load_dataset(dataset_path)
    except EvidenceLensError as exc:
        _fail(str(exc))
    if dataset.split == "heldout" and not allow_heldout:
        _fail("dataset is held out; pass --allow-heldout only for release decisions")

    by_name = {config.name: config for config in DEFAULT_CONFIGS}
    selected = []
    for name in (part.strip() for part in configs.split(",")):
        if not name:
            continue
        if name not in by_name:
            _fail(f"unknown config '{name}'; available: {', '.join(by_name)}")
        selected.append(by_name[name])
    if not selected:
        _fail("no configs selected")

    try:
        report = run_ablation(
            database,
            dataset,
            FastEmbedEmbedder(settings.embedding_model),
            configs=selected,
            reranker=CrossEncoderReranker(settings.reranker_model),
            k=k,
            candidate_k=candidate_k,
        )
    except EvidenceLensError as exc:
        _fail(str(exc))

    table = Table(title=f"Ablation: {report.dataset_name} ({report.split})")
    table.add_column("config")
    table.add_column("recall", justify="right")
    table.add_column("precision", justify="right")
    table.add_column("nDCG", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("diversity", justify="right")
    table.add_column("source cov.", justify="right")
    for result in report.results:
        table.add_row(
            result.config.name,
            f"{result.recall:.3f}" if result.evaluated else "n/a",
            f"{result.precision:.3f}" if result.evaluated else "n/a",
            f"{result.ndcg:.3f}" if result.evaluated else "n/a",
            f"{result.mrr:.3f}" if result.evaluated else "n/a",
            f"{result.diversity:.3f}" if result.evaluated else "n/a",
            f"{result.source_coverage:.3f}" if result.evaluated else "n/a",
        )
    console.print(table)
    if any(result.evaluated == 0 for result in report.results):
        console.print("[yellow]warning:[/yellow] some configs evaluated no labeled questions")

    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        json_path = output / f"eval-{stamp}.json"
        md_path = output / f"eval-{stamp}.md"
        json_path.write_text(report.to_json(), encoding="utf-8")
        md_path.write_text(report.to_markdown(), encoding="utf-8")
        console.print(f"wrote {json_path} and {md_path}")


@eval_app.command("stats")
def eval_stats(
    dataset_path: Annotated[Path, typer.Argument(help="Gold dataset JSON file.")],
) -> None:
    """Show dataset composition and label density."""
    try:
        dataset = load_dataset(dataset_path)
    except EvidenceLensError as exc:
        _fail(str(exc))
    stats = dataset_stats(dataset)

    table = Table(title=f"Dataset: {dataset.name} ({dataset.split})")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("schema", f"v{dataset.schema_version}")
    table.add_row("questions", str(stats.questions))
    table.add_row("answerable", str(stats.answerable))
    table.add_row("unanswerable", str(stats.unanswerable))
    table.add_row("evidence labels", str(stats.evidence_labels))
    table.add_row("questions with aspects", str(stats.questions_with_aspects))
    table.add_row("average aspects", f"{stats.average_aspects:.2f}")
    table.add_row("duplicate quotes", str(stats.duplicate_quotes))
    table.add_row(
        "types",
        ", ".join(f"{name}: {count}" for name, count in stats.by_type.items()),
    )
    console.print(table)


@eval_app.command("validate")
def eval_validate(
    ctx: typer.Context,
    dataset_path: Annotated[Path, typer.Argument(help="Gold dataset JSON file.")],
    corpus: Annotated[
        bool,
        typer.Option("--corpus", help="Also resolve labels against the local index."),
    ] = False,
) -> None:
    """Validate a gold dataset file, optionally against the local corpus."""
    try:
        dataset = load_dataset(dataset_path)
    except EvidenceLensError as exc:
        _fail(str(exc))
    console.print(
        f"valid: {dataset.name} ({dataset.split}, schema v{dataset.schema_version},"
        f" {len(dataset.questions)} questions)"
    )

    if corpus:
        database = Database(_settings(ctx).database_path)
        if not database.exists():
            _fail("database not initialised; run 'evidencelens db init'")
        issues = validate_dataset_against_corpus(database, dataset)
        if issues:
            for issue in issues:
                err_console.print(f"[red]{issue.question_id}:[/red] {issue.problem}")
            raise typer.Exit(code=1)
        console.print("corpus labels: all resolved")


@eval_app.command("answers")
def eval_answers(
    ctx: typer.Context,
    dataset_path: Annotated[Path, typer.Argument(help="Gold dataset JSON file.")],
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1, max=50)] = 8,
    configs: Annotated[
        str, typer.Option("--configs", help="Comma-separated answer config names.")
    ] = "baseline",
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Evaluate only the first N questions.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", help="Write a Markdown report.")
    ] = None,
    allow_heldout: Annotated[
        bool,
        typer.Option(
            "--allow-heldout",
            help="Permit running the held-out split (release decisions only).",
        ),
    ] = False,
) -> None:
    """Evaluate answers: correctness, citations, abstention and selective risk."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")

    try:
        dataset = load_dataset(dataset_path)
    except EvidenceLensError as exc:
        _fail(str(exc))
    if dataset.split == "heldout" and not allow_heldout:
        _fail("dataset is held out; pass --allow-heldout only for release decisions")

    if limit is not None:
        dataset = replace(dataset, questions=dataset.questions[:limit])

    by_name = dict(ANSWER_CONFIGS)
    selected = []
    for name in (part.strip() for part in configs.split(",")):
        if not name:
            continue
        if name not in by_name:
            _fail(f"unknown answer config '{name}'; available: {', '.join(by_name)}")
        selected.append(by_name[name])
    if not selected:
        _fail("no answer configs selected")

    llm = _llm(settings)
    embedder = FastEmbedEmbedder(settings.embedding_model)
    reranker = CrossEncoderReranker(settings.reranker_model)

    def factory(config: AnswerConfig) -> AnswerService:
        planner = HeuristicPlanner() if config.planner == "heuristic" else LLMPlanner(llm)
        retriever = HybridRetriever(database, embedder, reranker)
        return AnswerService(
            database,
            retriever,
            llm,
            planner=planner,
            verification=config.verification,
            use_mmr=config.mmr,
            expand_context=config.expand,
            multi_hop=config.multi_hop,
            map_reduce=config.map_reduce,
        )

    console.print(f"evaluating {len(selected)} config(s) x {len(dataset.questions)} question(s)")
    try:
        report = evaluate_answer_matrix(
            database,
            dataset,
            factory,
            LLMJudge(llm),
            configs=selected,
            top_k=top_k,
            llm_model=settings.llm_model,
            judge_model=settings.llm_model,
        )
    except EvidenceLensError as exc:
        _fail(str(exc))

    table = Table(title=f"Answer evaluation: {dataset.name} ({dataset.split})")
    table.add_column("config")
    table.add_column("correctness", justify="right")
    table.add_column("citation P", justify="right")
    table.add_column("citation R", justify="right")
    table.add_column("abstention P", justify="right")
    table.add_column("abstention R", justify="right")
    table.add_column("coverage", justify="right")
    table.add_column("risk", justify="right")
    for result in report.results:
        answer_report = result.report
        table.add_row(
            result.config.name,
            f"{answer_report.mean_correctness:.3f}",
            f"{answer_report.citation_precision:.3f}",
            f"{answer_report.citation_recall:.3f}",
            "n/a"
            if answer_report.abstention_precision is None
            else f"{answer_report.abstention_precision:.3f}",
            "n/a"
            if answer_report.abstention_recall is None
            else f"{answer_report.abstention_recall:.3f}",
            f"{answer_report.coverage:.3f}",
            f"{answer_report.risk:.3f}",
        )
    console.print(table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.to_markdown(), encoding="utf-8")
        console.print(f"wrote {output}")


@eval_app.command("claims")
def eval_claims(
    ctx: typer.Context,
    dataset_path: Annotated[Path, typer.Argument(help="Claim dataset JSON file.")],
    output: Annotated[
        Path | None, typer.Option("--output", help="Write a Markdown report.")
    ] = None,
) -> None:
    """Measure verifier accuracy on human-labeled claims."""
    settings = _settings(ctx)
    try:
        dataset = load_claim_dataset(dataset_path)
    except EvidenceLensError as exc:
        _fail(str(exc))

    llm = _llm(settings)
    report = evaluate_verifier(dataset, LLMClaimVerifier(llm))

    table = Table(title=f"Claim verification: {dataset.name}")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("claims", str(len(report.scores)))
    table.add_row("accuracy", f"{report.accuracy:.3f}")
    table.add_row("macro F1", f"{report.macro_f1:.3f}")
    for verdict, value in report.per_verdict_f1.items():
        table.add_row(f"F1 {verdict}", f"{value:.3f}")
    console.print(table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.to_markdown(), encoding="utf-8")
        console.print(f"wrote {output}")


@app.command()
def serve(
    ctx: typer.Context,
    host: Annotated[str, typer.Option("--host", help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8000,
    token: Annotated[
        str | None,
        typer.Option(
            "--token",
            envvar="EVIDENCELENS_API_TOKEN",
            help="Require a bearer token for API requests.",
        ),
    ] = None,
) -> None:
    """Run the local API and trace-inspector UI."""
    settings = _settings(ctx)
    if host not in {"127.0.0.1", "localhost", "::1"} and not token:
        _fail("refusing to bind a non-loopback address without --token")

    import uvicorn

    from evidencelens.api import create_app

    uvicorn.run(create_app(settings, api_token=token), host=host, port=port)


@db_app.command("init")
def db_init(ctx: typer.Context) -> None:
    """Create the data directory and apply pending migrations."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    try:
        schema_version = database.initialize()
    except EvidenceLensError as exc:
        _fail(str(exc))
    console.print(f"database ready at [bold]{database.path}[/bold] (schema v{schema_version})")


@db_app.command("status")
def db_status(ctx: typer.Context) -> None:
    """Show the schema version of the local database."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        console.print(f"no database at {database.path}; run 'evidencelens db init'")
        return
    try:
        schema_version = database.schema_version()
    except EvidenceLensError as exc:
        _fail(str(exc))
    console.print(f"database: {database.path}")
    console.print(f"schema:   v{schema_version} (latest v{LATEST_SCHEMA_VERSION})")
    with database.session() as conn:
        generation = active_generation(conn)
    if generation is not None:
        dimension = generation.dimension if generation.dimension is not None else "unknown"
        console.print(
            f"generation: {generation.id} ({generation.embedding_model}, dim={dimension})"
        )
    else:
        console.print("generation: none (run 'evidencelens index')")


@db_app.command("gc")
def db_gc(ctx: typer.Context) -> None:
    """Remove units and ANN artifacts from inactive index generations."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")
    try:
        result = collect_garbage(database)
    except EvidenceLensError as exc:
        _fail(str(exc))
    console.print(
        f"removed {result.removed_units} units and {result.removed_artifacts} ANN artifact(s)"
    )


@db_app.command("backup")
def db_backup(
    ctx: typer.Context,
    destination: Annotated[
        Path | None,
        typer.Argument(help="Backup file (default: <data-dir>/backups/<timestamp>.db)."),
    ] = None,
) -> None:
    """Write a consistent snapshot of the database."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")
    target = destination
    if target is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = settings.data_dir / "backups" / f"evidencelens-{stamp}.db"
    try:
        written = database.backup(target)
    except EvidenceLensError as exc:
        _fail(str(exc))
    console.print(f"backup written to {written}")


@db_app.command("prune")
def db_prune(
    ctx: typer.Context,
    traces_days: Annotated[
        int | None, typer.Option("--traces-days", min=1, help="Delete traces older than N days.")
    ] = None,
    cache_days: Annotated[
        int | None,
        typer.Option("--cache-days", min=1, help="Delete cached LLM responses older than N days."),
    ] = None,
) -> None:
    """Delete old traces and cached LLM responses."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")
    if traces_days is None and cache_days is None:
        _fail("provide --traces-days and/or --cache-days")
    result = prune(database, traces_days=traces_days, cache_days=cache_days)
    console.print(f"removed {result.traces} trace(s) and {result.cache_entries} cache entr(ies)")


@app.command()
def worker(
    ctx: typer.Context,
    once: Annotated[
        bool, typer.Option("--once", help="Process queued jobs once and exit.")
    ] = False,
    poll: Annotated[float, typer.Option("--poll", min=0.1, help="Seconds between polls.")] = 1.0,
) -> None:
    """Run background ingestion/indexing jobs."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        _fail("database not initialised; run 'evidencelens db init'")
    processed = run_forever(database, build_handlers(settings), poll_seconds=poll, once=once)
    console.print(f"processed {processed} job(s)")


@jobs_app.command("list")
def jobs_list(
    ctx: typer.Context,
    status: Annotated[
        str | None, typer.Option("--status", help="pending, running, done or failed.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 20,
) -> None:
    """List background jobs."""
    settings = _settings(ctx)
    database = Database(settings.database_path)
    if not database.exists():
        console.print("no jobs yet")
        return
    if status is not None and status not in STATUSES:
        _fail(f"status must be one of: {', '.join(STATUSES)}")
    jobs = list_jobs(database, status=status, limit=limit)
    if not jobs:
        console.print("no jobs")
        return

    table = Table(title="Jobs")
    table.add_column("id")
    table.add_column("kind")
    table.add_column("status")
    table.add_column("attempts", justify="right")
    table.add_column("created")
    table.add_column("error")
    for job in jobs:
        table.add_row(
            job.id[:12],
            job.kind,
            job.status,
            str(job.attempts),
            job.created_at[:19],
            escape((job.error or "")[:60]),
        )
    console.print(table)


def main() -> None:
    """Console-script entry point."""
    app()
