"""Smoke tests for the CLI surface."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from evidencelens import __version__
from evidencelens.cli import app
from evidencelens.store import LATEST_SCHEMA_VERSION
from evidencelens.store.database import Database
from evidencelens.tracing import TraceRecorder

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_help_without_command() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code in (0, 2)
    assert "evidencelens" in result.stdout.lower()


def test_doctor_reports_environment(tmp_path: Path) -> None:
    result = runner.invoke(app, ["--data-dir", str(tmp_path / "data"), "doctor"])
    assert result.exit_code == 0, result.output
    assert "fts5" in result.output
    assert "disk" in result.output


def test_db_init_and_status(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    init = runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    assert init.exit_code == 0, init.output
    assert (data_dir / "evidencelens.db").exists()

    status = runner.invoke(app, ["--data-dir", str(data_dir), "db", "status"])
    assert status.exit_code == 0, status.output
    assert f"v{LATEST_SCHEMA_VERSION}" in status.output


def test_db_status_without_database(tmp_path: Path) -> None:
    result = runner.invoke(app, ["--data-dir", str(tmp_path / "nothing"), "db", "status"])
    assert result.exit_code == 0
    assert "no database" in result.output


def test_db_backup_and_prune(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    backup = tmp_path / "backup.db"
    result = runner.invoke(app, ["--data-dir", str(data_dir), "db", "backup", str(backup)])
    assert result.exit_code == 0, result.output
    assert backup.exists()

    no_window = runner.invoke(app, ["--data-dir", str(data_dir), "db", "prune"])
    assert no_window.exit_code == 1

    pruned = runner.invoke(app, ["--data-dir", str(data_dir), "db", "prune", "--traces-days", "30"])
    assert pruned.exit_code == 0, pruned.output


def test_add_and_docs_commands(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    source = tmp_path / "note.md"
    source.write_text("# Note\n\nBody text.\n", encoding="utf-8")

    added = runner.invoke(app, ["--data-dir", str(data_dir), "add", str(source)])
    assert added.exit_code == 0, added.output
    assert "ingested" in added.output

    listing = runner.invoke(app, ["--data-dir", str(data_dir), "docs", "list"])
    assert listing.exit_code == 0, listing.output
    assert "Note" in listing.output

    document_id = added.output.split("-> ")[1].split()[0]
    shown = runner.invoke(app, ["--data-dir", str(data_dir), "docs", "show", document_id])
    assert shown.exit_code == 0, shown.output
    assert "Note" in shown.output


def test_index_and_search_commands(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    source = tmp_path / "note.md"
    source.write_text(
        "# Note\n\nHybrid retrieval combines lexical and dense signals.\n", encoding="utf-8"
    )
    runner.invoke(app, ["--data-dir", str(data_dir), "add", str(source)])

    indexed = runner.invoke(app, ["--data-dir", str(data_dir), "index", "--no-embeddings"])
    assert indexed.exit_code == 0, indexed.output
    assert "units" in indexed.output

    found = runner.invoke(app, ["--data-dir", str(data_dir), "search", "retrieval"])
    assert found.exit_code == 0, found.output
    assert "retrieval" in found.output.lower()


def test_ask_requires_llm_configuration(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    result = runner.invoke(app, ["--data-dir", str(data_dir), "ask", "What is retrieval?"])
    assert result.exit_code == 1
    assert "no LLM configured" in result.output


def test_trace_list_and_show(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    database = Database(data_dir / "evidencelens.db")
    recorder = TraceRecorder(database, "What is retrieval?")
    with recorder.stage("retrieval") as data:
        data["units"] = 3
    trace_id = recorder.finish(answer="Retrieval finds relevant text [E1].")

    listed = runner.invoke(app, ["--data-dir", str(data_dir), "trace", "list"])
    assert listed.exit_code == 0, listed.output
    assert "What is retrieval?" in listed.output

    shown = runner.invoke(app, ["--data-dir", str(data_dir), "trace", "show", trace_id[:12]])
    assert shown.exit_code == 0, shown.output
    assert "retrieval" in shown.output
    assert "Answer" in shown.output


def test_eval_run_lexical_config(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    source = tmp_path / "note.md"
    source.write_text("# Note\n\nReciprocal Rank Fusion combines rankings.\n", encoding="utf-8")
    runner.invoke(app, ["--data-dir", str(data_dir), "add", str(source)])
    runner.invoke(app, ["--data-dir", str(data_dir), "index", "--no-embeddings"])
    dataset = tmp_path / "questions.json"
    dataset.write_text(
        '{"name": "mini", "questions": [{"id": "q1",'
        ' "question": "How are rankings combined?",'
        ' "expected_phrases": ["Reciprocal Rank Fusion"]}]}',
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["--data-dir", str(data_dir), "eval", "run", str(dataset), "--configs", "lexical"],
    )
    assert result.exit_code == 0, result.output
    assert "lexical" in result.output


def test_eval_validate(tmp_path: Path) -> None:
    dataset = tmp_path / "questions.json"
    dataset.write_text(
        '{"schema_version": 2, "name": "mini", "questions": [{"id": "q1",'
        ' "question": "How?", "expected_phrases": ["answer"]}]}',
        encoding="utf-8",
    )
    result = runner.invoke(app, ["eval", "validate", str(dataset)])
    assert result.exit_code == 0, result.output
    assert "valid" in result.output


def test_eval_validate_rejects_bad_dataset(tmp_path: Path) -> None:
    dataset = tmp_path / "bad.json"
    dataset.write_text('{"name": "x", "questions": []}', encoding="utf-8")
    result = runner.invoke(app, ["eval", "validate", str(dataset)])
    assert result.exit_code == 1


def test_eval_stats_and_corpus_validation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    source = tmp_path / "note.md"
    source.write_text("# Note\n\nReciprocal Rank Fusion combines rankings.\n", encoding="utf-8")
    runner.invoke(app, ["--data-dir", str(data_dir), "add", str(source)])
    runner.invoke(app, ["--data-dir", str(data_dir), "index", "--no-embeddings"])

    dataset = tmp_path / "questions.json"
    dataset.write_text(
        '{"schema_version": 2, "name": "mini", "questions": [{"id": "q1",'
        ' "question": "How?", "expected_evidence": [{"quote": "Reciprocal Rank Fusion"}]}]}',
        encoding="utf-8",
    )

    stats = runner.invoke(app, ["eval", "stats", str(dataset)])
    assert stats.exit_code == 0, stats.output
    assert "questions" in stats.output

    valid = runner.invoke(
        app, ["--data-dir", str(data_dir), "eval", "validate", str(dataset), "--corpus"]
    )
    assert valid.exit_code == 0, valid.output
    assert "all resolved" in valid.output

    bad = tmp_path / "bad.json"
    bad.write_text(
        '{"schema_version": 2, "name": "bad", "questions": [{"id": "q1",'
        ' "question": "How?", "expected_evidence": [{"quote": "not present"}]}]}',
        encoding="utf-8",
    )
    invalid = runner.invoke(
        app, ["--data-dir", str(data_dir), "eval", "validate", str(bad), "--corpus"]
    )
    assert invalid.exit_code == 1


def test_eval_run_refuses_heldout_split(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    dataset = tmp_path / "heldout.json"
    dataset.write_text(
        '{"schema_version": 2, "name": "held", "split": "heldout", "questions":'
        ' [{"id": "q1", "question": "How?", "expected_phrases": ["answer"]}]}',
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        ["--data-dir", str(data_dir), "eval", "run", str(dataset), "--configs", "lexical"],
    )
    assert result.exit_code == 1
    assert "held out" in result.output


def test_queue_and_worker_process_ingest(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    runner.invoke(app, ["--data-dir", str(data_dir), "db", "init"])
    source = tmp_path / "queued.md"
    source.write_text("# Queued\n\nBody.\n", encoding="utf-8")

    queued = runner.invoke(app, ["--data-dir", str(data_dir), "add", "--queue", str(source)])
    assert queued.exit_code == 0, queued.output
    assert "queued job_" in queued.output

    listing = runner.invoke(app, ["--data-dir", str(data_dir), "jobs", "list"])
    assert listing.exit_code == 0, listing.output
    assert "ingest" in listing.output

    worked = runner.invoke(app, ["--data-dir", str(data_dir), "worker", "--once"])
    assert worked.exit_code == 0, worked.output
    assert "processed 1 job(s)" in worked.output

    documents = runner.invoke(app, ["--data-dir", str(data_dir), "docs", "list"])
    assert "Queued" in documents.output

    done = runner.invoke(app, ["--data-dir", str(data_dir), "jobs", "list", "--status", "done"])
    assert done.exit_code == 0, done.output
    assert "done" in done.output
