"""Tests for ANN artifacts: recall against exact search, freshness, wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from evidencelens.index.ann import (
    build_ann_index,
    load_ann_index,
    maybe_build_ann_index,
)
from evidencelens.index.generations import active_generation
from evidencelens.index.indexer import Indexer
from evidencelens.index.search import search_dense
from evidencelens.ingest.service import Ingestor
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder

VOCABULARY = [f"term{index}" for index in range(32)]
DOCUMENT = "# Doc\n\n" + " ".join(f"term{index} appears in context." for index in range(12))


def _seeded(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    source = tmp_path / "doc.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=16).index_document(
        ingested.document_id
    )
    return database


def _generation_id(database: Database) -> str:
    with database.session() as conn:
        generation = active_generation(conn)
    assert generation is not None
    return generation.id


def _insert_synthetic_units(
    database: Database, generation_id: str, count: int, dimension: int, *, start: int = 0
) -> None:
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(count, dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    with database.session() as conn:
        document_id = conn.execute("SELECT id FROM documents LIMIT 1").fetchone()["id"]
        for number in range(count):
            conn.execute(
                "INSERT INTO units (id, document_id, ordinal, kind, text, breadcrumb,"
                " char_start, char_end, embedding, embedding_model, created_at,"
                " generation_id) VALUES (?, ?, ?, 'text', ?, 'probe', 0, 1, ?, ?,"
                " '2026-01-01T00:00:00+00:00', ?)",
                (
                    f"synthetic_{start + number}",
                    document_id,
                    1000 + start + number,
                    f"probe unit {start + number}",
                    vectors[number].tobytes(),
                    "test/bag-of-words",
                    generation_id,
                ),
            )


def _load_vectors(database: Database, generation_id: str) -> tuple[list[str], np.ndarray]:
    with database.session() as conn:
        rows = conn.execute(
            "SELECT id, embedding FROM units WHERE generation_id = ? ORDER BY id",
            (generation_id,),
        ).fetchall()
    ids = [str(row["id"]) for row in rows]
    matrix = np.vstack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
    return ids, matrix


def test_ann_recall_against_exact_search(tmp_path: Path) -> None:
    database = _seeded(tmp_path)
    generation_id = _generation_id(database)
    _insert_synthetic_units(database, generation_id, 500, len(VOCABULARY))

    assert build_ann_index(database, generation_id, m=16) is not None

    with database.session() as conn:
        generation = active_generation(conn)
    assert generation is not None
    ann = load_ann_index(database, generation)
    assert ann is not None

    ids, matrix = _load_vectors(database, generation_id)
    rng = np.random.default_rng(11)
    recalls = []
    for _ in range(10):
        query = rng.normal(size=matrix.shape[1]).astype(np.float32)
        query /= np.linalg.norm(query)
        exact = {ids[index] for index in np.argsort(-(matrix @ query))[:10]}
        approximate = {unit_id for unit_id, _ in ann.search(query, 10)}
        recalls.append(len(exact & approximate) / len(exact))
    assert sum(recalls) / len(recalls) >= 0.9


def test_stale_artifact_is_ignored(tmp_path: Path) -> None:
    database = _seeded(tmp_path)
    generation_id = _generation_id(database)
    _insert_synthetic_units(database, generation_id, 50, len(VOCABULARY))
    build_ann_index(database, generation_id, m=8)

    with database.session() as conn:
        generation = active_generation(conn)
    assert generation is not None
    assert load_ann_index(database, generation) is not None

    # Any unit write bumps the generation revision and invalidates the artifact.
    with database.session() as conn:
        document_id = conn.execute("SELECT id FROM documents LIMIT 1").fetchone()["id"]
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=16).index_document(document_id)

    with database.session() as conn:
        refreshed = active_generation(conn)
    assert refreshed is not None
    assert load_ann_index(database, refreshed) is None


def test_maybe_build_respects_min_units(tmp_path: Path) -> None:
    database = _seeded(tmp_path)
    assert maybe_build_ann_index(database, min_units=10**9) is None
    assert maybe_build_ann_index(database, min_units=0) is not None


def test_artifact_is_cached_in_process(tmp_path: Path) -> None:
    database = _seeded(tmp_path)
    generation_id = _generation_id(database)
    build_ann_index(database, generation_id, m=8)
    with database.session() as conn:
        generation = active_generation(conn)
    assert generation is not None
    first = load_ann_index(database, generation)
    second = load_ann_index(database, generation)
    assert first is not None
    assert first is second


def test_search_dense_uses_ann_artifact(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    database = _seeded(tmp_path)
    with database.session() as conn:
        unit_id = conn.execute("SELECT id FROM units LIMIT 1").fetchone()["id"]

    called = {"value": False}

    class FakeAnn:
        def search(self, query, k):  # type: ignore[no-untyped-def]
            return [(unit_id, 123.0)]

    def fake_loader(*args, **kwargs):  # type: ignore[no-untyped-def]
        called["value"] = True
        return FakeAnn()

    monkeypatch.setattr("evidencelens.index.search.load_ann_index", fake_loader)
    hits = search_dense(database, BagOfWordsEmbedder(VOCABULARY), "term0 context")
    assert called["value"]
    assert hits[0].unit_id == unit_id


def test_collection_filter_bypasses_ann(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    database = _seeded(tmp_path)

    def forbidden(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("ANN must not be used with a collection filter")

    monkeypatch.setattr("evidencelens.index.search.load_ann_index", forbidden)
    # Must not raise: the exact path applies the filter.
    search_dense(database, BagOfWordsEmbedder(VOCABULARY), "term0", collection_id="c1")
