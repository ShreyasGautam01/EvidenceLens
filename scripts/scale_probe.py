"""Synthetic-vector scaling probe for dense search.

Inserts random normalized vectors directly into an active generation so the
scan cost can be measured at corpus sizes where embedding real text would
take hours. Query embedding is real (and included in the timing).

    uv run python scripts/scale_probe.py --units 10000 50000 100000
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from evidencelens.config import Settings
from evidencelens.index import FastEmbedEmbedder, Indexer, search_dense
from evidencelens.index.generations import active_generation
from evidencelens.ingest import Ingestor
from evidencelens.store.database import Database

DIMENSION = 384
BATCH = 2000
QUERIES = 20


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[position]


def seed_database(database: Database, embedder: FastEmbedEmbedder, units: int) -> None:
    source = database.path.parent / "seed.md"
    source.write_text(
        "# Seed\n\nSeed document for the scaling probe.\n", encoding="utf-8"
    )
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, embedder, target_tokens=64).index_document(ingested.document_id)

    rng = np.random.default_rng(0)
    vector = rng.normal(size=DIMENSION).astype(np.float32)
    vector /= np.linalg.norm(vector)
    blob = vector.tobytes()

    with database.session() as conn:
        generation = active_generation(conn)
        assert generation is not None
        document_id = conn.execute("SELECT id FROM documents LIMIT 1").fetchone()["id"]
        for start in range(0, units, BATCH):
            rows = [
                (
                    f"probe_{number}",
                    document_id,
                    number,
                    "text",
                    f"probe unit {number}",
                    "probe",
                    0,
                    1,
                    blob,
                    embedder.model_name,
                    "2026-01-01T00:00:00+00:00",
                    generation.id,
                )
                for number in range(start, min(start + BATCH, units))
            ]
            conn.executemany(
                "INSERT INTO units"
                " (id, document_id, ordinal, kind, text, breadcrumb, char_start,"
                "  char_end, embedding, embedding_model, created_at, generation_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    # Checkpoint after the write transaction commits, so the size is real.
    with database.session() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def measure(database: Database, embedder: FastEmbedEmbedder) -> tuple[float, float]:
    queries = [f"probe query {number}" for number in range(QUERIES)]
    search_dense(database, embedder, queries[0], limit=10)
    timings: list[float] = []
    for query in queries:
        started = time.perf_counter()
        search_dense(database, embedder, query, limit=10)
        timings.append((time.perf_counter() - started) * 1000)
    return statistics.median(timings), percentile(timings, 0.95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, nargs="+", default=[10_000, 50_000])
    args = parser.parse_args()

    embedder = FastEmbedEmbedder(Settings().embedding_model)
    print("units      dense p50   dense p95   db size")
    for units in args.units:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(data_dir=Path(directory) / "data")
            database = Database(settings.database_path)
            database.initialize()
            started = time.perf_counter()
            seed_database(database, embedder, units)
            insert_seconds = time.perf_counter() - started
            p50, p95 = measure(database, embedder)
            size_mb = database.path.stat().st_size / (1024 * 1024)
            print(
                f"{units:<10} {p50:>8.1f}ms {p95:>9.1f}ms {size_mb:>8.1f}MB"
                f"  (insert {insert_seconds:.1f}s)"
            )


if __name__ == "__main__":
    main()
