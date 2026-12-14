"""Scaling probe for dense search.

Two modes:

- synthetic (default): random normalized vectors are inserted directly, so the
  scan cost is measurable at sizes where embedding real text would take hours.
- real (``--real``): a synthetic Markdown corpus is embedded with the real
  model, so ANN recall is measured on real embedding geometry.

    uv run python scripts/scale_probe.py --units 10000 50000 100000
    uv run python scripts/scale_probe.py --real --documents 120 --sections 40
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
from evidencelens.index.ann import build_ann_index
from evidencelens.index.generations import active_generation
from evidencelens.ingest import Ingestor
from evidencelens.store.database import Database

DIMENSION = 384
BATCH = 2000
QUERIES = 20
WORDS = [
    "retrieval",
    "evidence",
    "ranking",
    "fusion",
    "context",
    "verification",
    "grounding",
    "citation",
    "section",
    "budget",
    "candidate",
    "precision",
    "recall",
    "hybrid",
    "lexical",
    "dense",
    "rerank",
    "claim",
    "support",
    "trace",
]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[position]


def _document(number: int, sections: int) -> str:
    lines = [f"# Document {number}", "", f"Introduction to {WORDS[number % len(WORDS)]}.", ""]
    for section in range(sections):
        lines.append(f"## Section {section}")
        lines.append("")
        lines.append(" ".join(WORDS[(section * 7 + offset) % len(WORDS)] for offset in range(40)))
        lines.append("")
    return "\n".join(lines)


def seed_synthetic(database: Database, embedder: FastEmbedEmbedder, units: int) -> None:
    source = database.path.parent / "seed.md"
    source.write_text("# Seed\n\nSeed document for the scaling probe.\n", encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, embedder, target_tokens=64).index_document(ingested.document_id)

    rng = np.random.default_rng(0)
    with database.session() as conn:
        generation = active_generation(conn)
        assert generation is not None
        document_id = conn.execute("SELECT id FROM documents LIMIT 1").fetchone()["id"]
        for start in range(0, units, BATCH):
            size = min(BATCH, units - start)
            vectors = rng.normal(size=(size, DIMENSION)).astype(np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            rows = [
                (
                    f"probe_{start + number}",
                    document_id,
                    start + number,
                    "text",
                    f"probe unit {start + number}",
                    "probe",
                    0,
                    1,
                    vectors[number].tobytes(),
                    embedder.model_name,
                    "2026-01-01T00:00:00+00:00",
                    generation.id,
                )
                for number in range(size)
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


def seed_real_corpus(
    database: Database, embedder: FastEmbedEmbedder, documents: int, sections: int
) -> int:
    corpus = database.path.parent / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    for number in range(documents):
        (corpus / f"doc-{number:03d}.md").write_text(_document(number, sections), encoding="utf-8")
    ingestor = Ingestor(database)
    document_ids = [ingestor.ingest_path(path).document_id for path in sorted(corpus.glob("*.md"))]
    indexer = Indexer(database, embedder, target_tokens=320)
    return sum(indexer.index_document(document_id).units for document_id in document_ids)


def measure(
    database: Database, embedder: FastEmbedEmbedder, queries: list[str]
) -> tuple[float, float, list[list[str]]]:
    search_dense(database, embedder, queries[0], limit=10)
    timings: list[float] = []
    rankings: list[list[str]] = []
    for query in queries:
        started = time.perf_counter()
        hits = search_dense(database, embedder, query, limit=10)
        timings.append((time.perf_counter() - started) * 1000)
        rankings.append([hit.unit_id for hit in hits])
    return statistics.median(timings), percentile(timings, 0.95), rankings


def recall_at_10(exact: list[list[str]], approximate: list[list[str]]) -> float:
    scores: list[float] = []
    for expected, actual in zip(exact, approximate, strict=True):
        expected_set = set(expected)
        if not expected_set:
            continue
        scores.append(len(expected_set & set(actual)) / len(expected_set))
    return sum(scores) / len(scores) if scores else 0.0


def probe(
    database: Database,
    embedder: FastEmbedEmbedder,
    label: str,
    insert_seconds: float,
    queries: list[str],
) -> None:
    exact_p50, exact_p95, exact_rankings = measure(database, embedder, queries)

    with database.session() as conn:
        generation = active_generation(conn)
    assert generation is not None
    started = time.perf_counter()
    ann_directory = build_ann_index(database, generation.id)
    build_seconds = time.perf_counter() - started
    assert ann_directory is not None
    ann_p50, ann_p95, ann_rankings = measure(database, embedder, queries)

    database_size = database.path.stat().st_size / (1024 * 1024)
    ann_size = sum(path.stat().st_size for path in ann_directory.rglob("*") if path.is_file()) / (
        1024 * 1024
    )
    print(
        f"{label:<12} {exact_p50:>8.1f}ms {exact_p95:>9.1f}ms"
        f" {ann_p50:>9.1f}ms {ann_p95:>9.1f}ms"
        f" {recall_at_10(exact_rankings, ann_rankings):>10.3f}"
        f" {database_size:>8.1f} {ann_size:>8.1f}"
        f"  (insert {insert_seconds:.1f}s, ann build {build_seconds:.1f}s)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, nargs="+", default=[10_000, 50_000])
    parser.add_argument(
        "--real",
        action="store_true",
        help="Embed a synthetic Markdown corpus instead of inserting random vectors.",
    )
    parser.add_argument("--documents", type=int, default=120)
    parser.add_argument("--sections", type=int, default=40)
    args = parser.parse_args()

    embedder = FastEmbedEmbedder(Settings().embedding_model)
    print("corpus      exact p50  exact p95    ann p50    ann p95  recall@10     db MB    ann MB")

    if args.real:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(data_dir=Path(directory) / "data")
            database = Database(settings.database_path)
            database.initialize()
            started = time.perf_counter()
            units = seed_real_corpus(database, embedder, args.documents, args.sections)
            insert_seconds = time.perf_counter() - started
            queries = [
                f"how does {WORDS[number % len(WORDS)]} affect retrieval ranking"
                for number in range(QUERIES)
            ]
            probe(database, embedder, f"real-{units}", insert_seconds, queries)
        return

    for units in args.units:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(data_dir=Path(directory) / "data")
            database = Database(settings.database_path)
            database.initialize()
            started = time.perf_counter()
            seed_synthetic(database, embedder, units)
            insert_seconds = time.perf_counter() - started
            queries = [f"probe query {number}" for number in range(QUERIES)]
            probe(database, embedder, str(units), insert_seconds, queries)


if __name__ == "__main__":
    main()
