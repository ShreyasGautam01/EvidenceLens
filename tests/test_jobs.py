"""Tests for the durable job queue and worker."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.jobs import claim_next, complete, enqueue, fail, list_jobs
from evidencelens.store.database import Database
from evidencelens.worker import run_once


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def test_enqueue_and_claim(database: Database) -> None:
    job_id = enqueue(database, "ingest", {"path": "a.md"})
    job = claim_next(database)
    assert job is not None
    assert job.id == job_id
    assert job.kind == "ingest"
    assert job.payload == {"path": "a.md"}
    assert job.status == "running"
    assert job.attempts == 1
    # A running job cannot be claimed twice.
    assert claim_next(database) is None


def test_complete_and_fail(database: Database) -> None:
    first = enqueue(database, "ingest", {})
    second = enqueue(database, "index", {})
    claim_next(database)
    claim_next(database)
    complete(database, first)
    fail(database, second, "boom")
    statuses = {job.id: job.status for job in list_jobs(database)}
    assert statuses[first] == "done"
    assert statuses[second] == "failed"


def test_retry_returns_job_to_queue(database: Database) -> None:
    job_id = enqueue(database, "ingest", {})
    claim_next(database)
    fail(database, job_id, "transient", retry=True)
    retried = claim_next(database)
    assert retried is not None
    assert retried.id == job_id
    assert retried.attempts == 2


def test_run_once_dispatches_and_records_failure(database: Database) -> None:
    seen: list[dict[str, object]] = []

    def handler(payload: dict[str, object]) -> None:
        seen.append(payload)

    enqueue(database, "ingest", {"path": "a.md"})
    assert run_once(database, {"ingest": handler}) is True
    assert seen == [{"path": "a.md"}]
    assert run_once(database, {"ingest": handler}) is False

    def failing(payload: dict[str, object]) -> None:
        raise RuntimeError("nope")

    enqueue(database, "broken", {})
    run_once(database, {"broken": failing})
    failed = next(job for job in list_jobs(database) if job.kind == "broken")
    assert failed.status == "failed"
    assert "RuntimeError: nope" in (failed.error or "")


def test_unknown_job_kind_fails(database: Database) -> None:
    enqueue(database, "mystery", {})
    run_once(database, {})
    job = list_jobs(database)[0]
    assert job.status == "failed"
    assert "unknown job kind" in (job.error or "")
