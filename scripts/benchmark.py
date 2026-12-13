"""Micro-benchmark for the local pipeline.

Generates a synthetic Markdown corpus, ingests and indexes it, then times
lexical and dense search:

    uv run python scripts/benchmark.py --documents 50 --sections 40

Numbers are environment-specific; the latest recorded run lives in
docs/benchmarks.md.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from evidencelens.config import Settings
from evidencelens.index import FastEmbedEmbedder, Indexer, search_dense, search_lexical
from evidencelens.ingest import Ingestor
from evidencelens.store.database import Database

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
    "document",
    "span",
    "structure",
    "hierarchy",
]


def synthetic_document(number: int, sections: int) -> str:
    lines = [
        f"# Document {number}",
        "",
        f"Introduction to {WORDS[number % len(WORDS)]} and retrieval.",
        "",
    ]
    for section in range(sections):
        lines.append(f"## Section {section}")
        lines.append("")
        body = " ".join(WORDS[(section * 7 + offset) % len(WORDS)] for offset in range(40))
        lines.append(body)
        lines.append("")
    return "\n".join(lines)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[position]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=50)
    parser.add_argument("--sections", type=int, default=40)
    parser.add_argument("--queries", type=int, default=30)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        settings = Settings(data_dir=root / "data")
        database = Database(settings.database_path)
        database.initialize()

        corpus = root / "corpus"
        corpus.mkdir()
        for number in range(args.documents):
            (corpus / f"doc-{number:03d}.md").write_text(
                synthetic_document(number, args.sections), encoding="utf-8"
            )

        ingestor = Ingestor(database)
        started = time.perf_counter()
        document_ids = [
            ingestor.ingest_path(path).document_id for path in sorted(corpus.glob("*.md"))
        ]
        ingest_seconds = time.perf_counter() - started

        embedder = FastEmbedEmbedder(settings.embedding_model)
        indexer = Indexer(database, embedder, target_tokens=settings.chunk_target_tokens)
        started = time.perf_counter()
        results = [indexer.index_document(document_id) for document_id in document_ids]
        index_seconds = time.perf_counter() - started
        units = sum(result.units for result in results)

        queries = [
            f"how does {WORDS[index % len(WORDS)]} affect ranking" for index in range(args.queries)
        ]
        search_lexical(database, queries[0], limit=10)
        search_dense(database, embedder, queries[0], limit=10)

        lexical_ms: list[float] = []
        dense_ms: list[float] = []
        embedding_ms: list[float] = []
        for query in queries:
            started = time.perf_counter()
            search_lexical(database, query, limit=10)
            lexical_ms.append((time.perf_counter() - started) * 1000)

            started = time.perf_counter()
            embedder.embed([query])
            embedding_ms.append((time.perf_counter() - started) * 1000)

            started = time.perf_counter()
            search_dense(database, embedder, query, limit=10)
            dense_ms.append((time.perf_counter() - started) * 1000)

        print(f"documents: {args.documents}  units: {units}  queries: {args.queries}")
        print(f"ingest: {ingest_seconds:.2f}s")
        print(f"index (embed): {index_seconds:.2f}s")
        print(
            f"lexical search: p50 {statistics.median(lexical_ms):.1f} ms"
            f"  p95 {percentile(lexical_ms, 0.95):.1f} ms"
        )
        print(
            f"query embedding: p50 {statistics.median(embedding_ms):.1f} ms"
            f"  p95 {percentile(embedding_ms, 0.95):.1f} ms"
        )
        print(
            f"dense search (incl. embedding): p50 {statistics.median(dense_ms):.1f} ms"
            f"  p95 {percentile(dense_ms, 0.95):.1f} ms"
        )


if __name__ == "__main__":
    main()
