"""Worker process: execute queued ingestion/indexing jobs.

Handlers are plain callables keyed by job kind. The worker claims one job
at a time, records failures on the job instead of dying, and is safe to
run alongside the API (SQLite WAL, one writer at a time).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from evidencelens.config import Settings
from evidencelens.index import FastEmbedEmbedder, Indexer
from evidencelens.index.ann import maybe_build_ann_index
from evidencelens.ingest import Ingestor
from evidencelens.jobs import claim_next, complete, fail
from evidencelens.store.database import Database

Handler = Callable[[dict[str, Any]], None]


def run_once(database: Database, handlers: Mapping[str, Handler]) -> bool:
    """Process one job. Returns False when the queue is empty."""
    job = claim_next(database)
    if job is None:
        return False
    handler = handlers.get(job.kind)
    if handler is None:
        fail(database, job.id, f"unknown job kind: {job.kind}")
        return True
    try:
        handler(job.payload)
    except Exception as exc:  # job failures are recorded, not raised
        fail(database, job.id, f"{type(exc).__name__}: {exc}")
    else:
        complete(database, job.id)
    return True


def run_forever(
    database: Database,
    handlers: Mapping[str, Handler],
    *,
    poll_seconds: float = 1.0,
    once: bool = False,
) -> int:
    """Process jobs until stopped (or until the queue is empty with ``once``)."""
    processed = 0
    while True:
        if run_once(database, handlers):
            processed += 1
            continue
        if once:
            return processed
        time.sleep(poll_seconds)


def build_handlers(settings: Settings) -> dict[str, Handler]:
    """Standard ingest/index handlers for the configured data directory."""
    database = Database(settings.database_path)

    def ingest(payload: dict[str, Any]) -> None:
        path = Path(str(payload["path"]))
        collection = str(payload.get("collection", "default"))
        Ingestor(database, collection=collection).ingest_path(
            path, max_bytes=settings.max_document_bytes
        )

    def index(payload: dict[str, Any]) -> None:
        embedder = FastEmbedEmbedder(settings.embedding_model)
        indexer = Indexer(database, embedder, target_tokens=settings.chunk_target_tokens)
        document_ids = payload.get("document_ids")
        if document_ids:
            for document_id in document_ids:
                indexer.index_document(str(document_id))
        else:
            indexer.index_all(rebuild=bool(payload.get("rebuild", False)))
            maybe_build_ann_index(database, min_units=settings.ann_min_units)

    return {"ingest": ingest, "index": index}
