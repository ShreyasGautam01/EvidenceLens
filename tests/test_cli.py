"""Smoke tests for the CLI surface."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from evidencelens import __version__
from evidencelens.cli import app
from evidencelens.store import LATEST_SCHEMA_VERSION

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
