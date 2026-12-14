"""Database maintenance: retention and housekeeping.

Traces and cached LLM responses grow without bound in normal use. Pruning is
explicit and opt-in: nothing is deleted unless a retention window is given.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from evidencelens.store.database import Database


@dataclass(frozen=True)
class PruneResult:
    """How many rows a pruning pass removed."""

    traces: int
    cache_entries: int


def _cutoff(days: int, now: datetime) -> str:
    return (now - timedelta(days=days)).isoformat()


def prune(
    database: Database,
    *,
    traces_days: int | None = None,
    cache_days: int | None = None,
    now: datetime | None = None,
) -> PruneResult:
    """Delete traces and LLM cache entries older than the given windows."""
    if traces_days is None and cache_days is None:
        raise ValueError("provide at least one retention window")
    moment = now if now is not None else datetime.now(UTC)
    removed_traces = 0
    removed_cache = 0

    with database.session() as conn:
        if traces_days is not None:
            cursor = conn.execute(
                "DELETE FROM traces WHERE created_at < ?", (_cutoff(traces_days, moment),)
            )
            removed_traces = max(cursor.rowcount, 0)
        if cache_days is not None:
            cursor = conn.execute(
                "DELETE FROM llm_cache WHERE created_at < ?",
                (_cutoff(cache_days, moment),),
            )
            removed_cache = max(cursor.rowcount, 0)

    return PruneResult(traces=removed_traces, cache_entries=removed_cache)
