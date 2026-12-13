"""Lexical (BM25) and dense (exact cosine) search over indexed units.

Exact vector search is the correctness baseline: it is fast enough for
local corpora and gives ground truth against which any ANN index can later
be measured.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from evidencelens.index.embedding import Embedder
from evidencelens.store.database import Database

_TOKEN = re.compile(r"[A-Za-z0-9_]+")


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
    """Turn free text into a safe FTS5 query of quoted terms (OR-joined)."""
    tokens = _TOKEN.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def search_lexical(database: Database, query: str, limit: int = 10) -> list[SearchHit]:
    """BM25 search over unit text and breadcrumbs."""
    match = _fts_query(query)
    if not match:
        return []
    with database.session() as conn:
        rows = conn.execute(
            "SELECT u.id, u.document_id, u.text, u.breadcrumb, u.char_start, u.char_end,"
            " u.page_start, u.page_end, bm25(units_fts) AS score"
            " FROM units_fts JOIN units u ON u.rowid = units_fts.rowid"
            " WHERE units_fts MATCH ? ORDER BY score LIMIT ?",
            (match, limit),
        ).fetchall()
    return [
        SearchHit(
            unit_id=str(row["id"]),
            document_id=str(row["document_id"]),
            text=str(row["text"]),
            breadcrumb=str(row["breadcrumb"]),
            score=-float(row["score"]),
            char_start=int(row["char_start"]),
            char_end=int(row["char_end"]),
            page_start=row["page_start"],
            page_end=row["page_end"],
        )
        for row in rows
    ]


def search_dense(
    database: Database,
    embedder: Embedder,
    query: str,
    limit: int = 10,
) -> list[SearchHit]:
    """Exact cosine search over stored unit embeddings."""
    if not query.strip():
        return []
    query_vector = np.asarray(embedder.embed([query])[0], dtype=np.float32)
    with database.session() as conn:
        rows = conn.execute(
            "SELECT id, document_id, text, breadcrumb, char_start, char_end,"
            " page_start, page_end, embedding FROM units WHERE embedding IS NOT NULL"
        ).fetchall()

    scored: list[tuple[float, sqlite3.Row]] = []
    for row in rows:
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        if vector.shape != query_vector.shape:
            continue
        scored.append((float(np.dot(vector, query_vector)), row))
    scored.sort(key=lambda item: item[0], reverse=True)

    return [
        SearchHit(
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
        for score, row in scored[:limit]
    ]
