"""Durable background jobs.

Ingestion and indexing are slow and CPU-bound. A job row plus a separate
worker keeps the API responsive and lets work survive restarts. The queue
is deliberately SQLite-backed: one writer, at-least-once semantics, no
extra infrastructure. Claiming is a single atomic ``UPDATE ... RETURNING``
so two workers can never take the same job.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from evidencelens.models.document import utc_now
from evidencelens.store.database import Database

STATUSES = ("pending", "running", "done", "failed")


@dataclass(frozen=True)
class Job:
    """One queued unit of work."""

    id: str
    kind: str
    payload: dict[str, Any]
    status: str
    attempts: int
    error: str | None
    created_at: str


def _from_row(row: Any) -> Job:
    return Job(
        id=str(row["id"]),
        kind=str(row["kind"]),
        payload=json.loads(row["payload_json"]),
        status=str(row["status"]),
        attempts=int(row["attempts"]),
        error=row["error"],
        created_at=str(row["created_at"]),
    )


def enqueue(database: Database, kind: str, payload: dict[str, Any]) -> str:
    """Queue a job and return its id."""
    job_id = f"job_{uuid.uuid4().hex[:24]}"
    with database.session() as conn:
        conn.execute(
            "INSERT INTO jobs (id, kind, payload_json, status, created_at)"
            " VALUES (?, ?, ?, 'pending', ?)",
            (job_id, kind, json.dumps(payload, ensure_ascii=False), utc_now().isoformat()),
        )
    return job_id


def claim_next(database: Database) -> Job | None:
    """Atomically claim the oldest pending job, if any."""
    with database.session() as conn:
        row = conn.execute(
            "UPDATE jobs SET status = 'running', attempts = attempts + 1,"
            " started_at = ?"
            " WHERE id = (SELECT id FROM jobs WHERE status = 'pending'"
            "             ORDER BY created_at LIMIT 1)"
            " RETURNING id, kind, payload_json, status, attempts, error, created_at",
            (utc_now().isoformat(),),
        ).fetchone()
    return _from_row(row) if row is not None else None


def complete(database: Database, job_id: str) -> None:
    with database.session() as conn:
        conn.execute(
            "UPDATE jobs SET status = 'done', finished_at = ?, error = NULL WHERE id = ?",
            (utc_now().isoformat(), job_id),
        )


def fail(database: Database, job_id: str, error: str, *, retry: bool = False) -> None:
    with database.session() as conn:
        conn.execute(
            "UPDATE jobs SET status = ?, error = ?, finished_at = ? WHERE id = ?",
            (
                "pending" if retry else "failed",
                error[:2000],
                utc_now().isoformat(),
                job_id,
            ),
        )


def list_jobs(database: Database, *, status: str | None = None, limit: int = 20) -> list[Job]:
    """Most recent jobs, newest first."""
    query = "SELECT * FROM jobs"
    params: list[object] = []
    if status is not None:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with database.session() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_from_row(row) for row in rows]
