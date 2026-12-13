"""Command-line interface for EvidenceLens."""

from __future__ import annotations

import platform
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Never

import typer
from rich.console import Console
from rich.table import Table

from evidencelens import __version__
from evidencelens.config import Settings, load_settings
from evidencelens.errors import EvidenceLensError
from evidencelens.logging import configure_logging
from evidencelens.store.database import Database
from evidencelens.store.migrations import LATEST_SCHEMA_VERSION

app = typer.Typer(
    name="evidencelens",
    help="Local-first, evidence-centric research intelligence over your documents.",
    no_args_is_help=True,
    add_completion=False,
)
db_app = typer.Typer(help="Database lifecycle commands.", no_args_is_help=True)
app.add_typer(db_app, name="db")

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
) -> None:
    """Global options shared by every command."""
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


def main() -> None:
    """Console-script entry point."""
    app()
