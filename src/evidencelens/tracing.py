"""Query tracing: record every stage of a query for inspection and evaluation.

A trace is the audit log of one answer: what was retrieved, how it was
scored, which evidence was selected and what the model returned. Traces
are persisted in SQLite and rendered by the CLI.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from evidencelens.models.trace import QueryTrace, StageRecord, TraceStatus
from evidencelens.store.database import Database


@dataclass(frozen=True)
class TraceSummary:
    """Compact row for trace listings."""

    id: str
    question: str
    status: str
    created_at: str
    duration_ms: int | None


class TraceRecorder:
    """Collects timed stages and persists the finished trace."""

    def __init__(self, database: Database, question: str) -> None:
        self._database = database
        self._question = question
        self._stages: list[StageRecord] = []
        self._manifest: dict[str, Any] | None = None
        self._started = time.perf_counter()
        self._trace_id = f"trc_{uuid.uuid4().hex[:24]}"

    @property
    def trace_id(self) -> str:
        return self._trace_id

    def set_manifest(self, manifest: Mapping[str, Any]) -> None:
        """Attach a reproducibility manifest; it is stored as the first stage."""
        self._manifest = dict(manifest)

    @contextmanager
    def stage(self, name: str) -> Iterator[dict[str, Any]]:
        """Time one stage; the yielded dict is stored as its payload."""
        started = time.perf_counter()
        payload: dict[str, Any] = {}
        try:
            yield payload
        finally:
            self._stages.append(
                StageRecord(
                    name=name,
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    data=payload,
                )
            )

    def finish(
        self,
        *,
        answer: str | None = None,
        status: TraceStatus = TraceStatus.SUCCEEDED,
    ) -> str:
        """Persist the trace and return its id."""
        duration_ms = int((time.perf_counter() - self._started) * 1000)
        stages = list(self._stages)
        if self._manifest is not None:
            stages.insert(0, StageRecord(name="manifest", duration_ms=0.0, data=self._manifest))
        trace = QueryTrace(
            id=self._trace_id,
            question=self._question,
            status=status,
            stages=stages,
            answer=answer,
        )
        with self._database.session() as conn:
            conn.execute(
                "INSERT INTO traces"
                " (id, question, status, answer, trace_json, created_at, duration_ms)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    trace.id,
                    trace.question,
                    trace.status.value,
                    trace.answer,
                    trace.model_dump_json(),
                    trace.created_at.isoformat(),
                    duration_ms,
                ),
            )
        return trace.id


def load_trace(database: Database, trace_id: str) -> QueryTrace | None:
    """Load one trace by exact id."""
    with database.session() as conn:
        row = conn.execute("SELECT trace_json FROM traces WHERE id = ?", (trace_id,)).fetchone()
    if row is None:
        return None
    return QueryTrace.model_validate_json(row["trace_json"])


def find_trace_ids(database: Database, prefix: str, *, limit: int = 2) -> list[str]:
    """Resolve a trace id prefix to matching ids (newest first)."""
    with database.session() as conn:
        rows = conn.execute(
            "SELECT id FROM traces WHERE id LIKE ? ORDER BY created_at DESC LIMIT ?",
            (f"{prefix}%", limit),
        ).fetchall()
    return [str(row["id"]) for row in rows]


def list_traces(database: Database, *, limit: int = 20) -> list[TraceSummary]:
    """Most recent traces, newest first."""
    with database.session() as conn:
        rows = conn.execute(
            "SELECT id, question, status, created_at, duration_ms"
            " FROM traces ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        TraceSummary(
            id=str(row["id"]),
            question=str(row["question"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            duration_ms=row["duration_ms"],
        )
        for row in rows
    ]
