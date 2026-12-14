"""Lexical (BM25) and dense (exact cosine) search over indexed units.

Exact vector search is the correctness baseline: it is fast enough for
local corpora and gives ground truth against which any ANN index can later
be measured.

Both search paths are generation-scoped: vectors from different embedding
configurations are never compared, and superseded generations are never
returned. Both accept an optional collection filter.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from evidencelens.errors import RetrievalError
from evidencelens.index.embedding import Embedder
from evidencelens.index.generations import active_generation
from evidencelens.index.vector_index import ExactNumpyIndex
from evidencelens.store.database import Database

_TOKEN = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

_COLUMNS = (
    "u.id, u.document_id, u.text, u.breadcrumb, u.char_start, u.char_end, u.page_start, u.page_end"
)


@dataclass(frozen=True)
class SearchHit:
    """One retrieved unit with its score and exact source span."""

    unit_id: str
    document_id: str
    text: str
    breadcrumb: str
    score: float
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 query of quoted terms (OR-joined).

    CJK text has no whitespace, so a whole run becomes one FTS token; prefix
    matching lets a query match the beginning of that run. Mid-run matching
    would need a CJK-aware tokenizer (e.g. trigram) and is out of scope.
    """
    tokens = _TOKEN.findall(query)
    if not tokens:
        return ""
    terms = []
    for token in tokens:
        term = f'"{token}"'
        if _CJK.search(token):
            term += "*"
        terms.append(term)
    return " OR ".join(terms)


def _hit(row: sqlite3.Row, score: float) -> SearchHit:
    return SearchHit(
        unit_id=str(row["id"]),
        document_id=str(row["document_id"]),
        text=str(row["text"]),
        breadcrumb=str(row["breadcrumb"]),
        score=score,
        char_start=int(row["char_start"]),
        char_end=int(row["char_end"]),
        page_start=row["page_start"],
        page_end=row["page_end"],
    )


def search_lexical(
    database: Database,
    query: str,
    limit: int = 10,
    *,
    collection_id: str | None = None,
) -> list[SearchHit]:
    """BM25 search over unit text and breadcrumbs."""
    match = _fts_query(query)
    if not match:
        return []
    with database.session() as conn:
        active = active_generation(conn)
        active_id = active.id if active is not None else None
        rows = conn.execute(
            f"SELECT {_COLUMNS}, bm25(units_fts) AS score"
            " FROM units_fts"
            " JOIN units u ON u.rowid = units_fts.rowid"
            " JOIN documents d ON d.id = u.document_id"
            " WHERE units_fts MATCH ?"
            "   AND (? IS NULL OR u.generation_id = ? OR u.generation_id IS NULL)"
            "   AND (? IS NULL OR d.collection_id = ?)"
            " ORDER BY score LIMIT ?",
            (match, active_id, active_id, collection_id, collection_id, limit),
        ).fetchall()
    return [_hit(row, -float(row["score"])) for row in rows]


def search_dense(
    database: Database,
    embedder: Embedder,
    query: str,
    limit: int = 10,
    *,
    collection_id: str | None = None,
) -> list[SearchHit]:
    """Exact cosine search over stored unit embeddings of the active generation."""
    if not query.strip():
        return []
    query_vector = np.asarray(embedder.embed([query])[0], dtype=np.float32)

    with database.session() as conn:
        active = active_generation(conn)
        if active is None:
            return []
        if active.config_hash != embedder.config.config_hash():
            raise RetrievalError(
                "active index was built with a different embedding configuration"
                f" ({active.embedding_model}); run 'evidencelens index --rebuild'"
            )
        rows = conn.execute(
            f"SELECT {_COLUMNS}, u.embedding FROM units u"
            " JOIN documents d ON d.id = u.document_id"
            " WHERE u.embedding IS NOT NULL AND u.generation_id = ?"
            "   AND (? IS NULL OR d.collection_id = ?)",
            (active.id, collection_id, collection_id),
        ).fetchall()

    rows_by_id: dict[str, sqlite3.Row] = {}
    ids: list[str] = []
    vectors: list[np.ndarray] = []
    for row in rows:
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        if vector.shape != query_vector.shape:
            continue
        unit_id = str(row["id"])
        ids.append(unit_id)
        vectors.append(vector)
        rows_by_id[unit_id] = row

    if not ids:
        return []

    index = ExactNumpyIndex()
    index.add(ids, np.vstack(vectors))
    return [
        _hit(rows_by_id[unit_id], score) for unit_id, score in index.search(query_vector, limit)
    ]
