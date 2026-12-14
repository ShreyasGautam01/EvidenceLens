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
from evidencelens.index.ann import load_ann_index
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
    """BM25 search over unit text and breadcrumbs.

    Queries containing CJK text are fused (RRF) across the unicode61 index
    and the trigram index: the former handles word and prefix matches, the
    latter arbitrary substrings inside unsegmented CJK runs.
    """
    unicode_match = _fts_query(query)
    if not unicode_match:
        return []
    trigram_match = _fts_query(_cjk_terms(query))
    short_cjk = [token for token in _TOKEN.findall(query) if _CJK.search(token) and len(token) < 3]

    with database.session() as conn:
        active = active_generation(conn)
        active_id = active.id if active is not None else None
        rows = _query_fts(conn, "units_fts", unicode_match, limit, active_id, collection_id)
        trigram_rows = (
            _query_fts(conn, "units_fts_trigram", trigram_match, limit, active_id, collection_id)
            if trigram_match
            else []
        )
        like_rows = (
            _query_like(conn, short_cjk, limit, active_id, collection_id) if short_cjk else []
        )

    if not trigram_rows and not like_rows:
        return [_hit(row, -float(row["score"])) for row in rows]

    scores: dict[str, float] = {}
    rows_by_id: dict[str, sqlite3.Row] = {}
    for ranking in (rows, trigram_rows, like_rows):
        for rank, row in enumerate(ranking, start=1):
            unit_id = str(row["id"])
            rows_by_id.setdefault(unit_id, row)
            scores[unit_id] = scores.get(unit_id, 0.0) + 1.0 / (60 + rank)

    ordered = sorted(scores, key=lambda unit_id: scores[unit_id], reverse=True)[:limit]
    return [_hit(rows_by_id[unit_id], scores[unit_id]) for unit_id in ordered]


def _query_fts(
    conn: sqlite3.Connection,
    table: str,
    match: str,
    limit: int,
    active_id: str | None,
    collection_id: str | None,
) -> list[sqlite3.Row]:
    return conn.execute(
        f"SELECT {_COLUMNS}, bm25({table}) AS score"
        f" FROM {table}"
        f" JOIN units u ON u.rowid = {table}.rowid"
        " JOIN documents d ON d.id = u.document_id"
        f" WHERE {table} MATCH ?"
        "   AND (? IS NULL OR u.generation_id = ? OR u.generation_id IS NULL)"
        "   AND (? IS NULL OR d.collection_id = ?)"
        f" ORDER BY bm25({table}) LIMIT ?",
        (match, active_id, active_id, collection_id, collection_id, limit),
    ).fetchall()


def _cjk_terms(query: str) -> str:
    """CJK tokens long enough for trigram matching (>= 3 characters)."""
    return " ".join(
        token for token in _TOKEN.findall(query) if _CJK.search(token) and len(token) >= 3
    )


def _query_like(
    conn: sqlite3.Connection,
    terms: list[str],
    limit: int,
    active_id: str | None,
    collection_id: str | None,
) -> list[sqlite3.Row]:
    """Substring fallback for 2-character CJK terms (trigram needs 3).

    This is an unindexed scan, deliberately limited to the rare short-CJK
    case, ordered toward shorter (more specific) units.
    """
    clauses = " OR ".join("u.text LIKE ?" for _ in terms)
    params = [f"%{term}%" for term in terms]
    return conn.execute(
        f"SELECT {_COLUMNS}, 0.0 AS score FROM units u"
        " JOIN documents d ON d.id = u.document_id"
        f" WHERE ({clauses})"
        "   AND (? IS NULL OR u.generation_id = ? OR u.generation_id IS NULL)"
        "   AND (? IS NULL OR d.collection_id = ?)"
        " ORDER BY length(u.text) LIMIT ?",
        (*params, active_id, active_id, collection_id, collection_id, limit),
    ).fetchall()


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

    # The ANN artifact cannot apply a collection filter, so filtered queries
    # always use the exact path.
    if collection_id is None:
        ann = load_ann_index(database, active)
        if ann is not None:
            # ANN generates candidates; exact rescoring restores precision.
            # HNSW top-k recall degrades on high-dimensional data, but its
            # recall@candidate_k is much higher than its recall@k.
            candidate_k = max(limit * 10, 100)
            ranked = ann.search(query_vector, candidate_k)
            if ranked:
                candidate_ids = [unit_id for unit_id, _ in ranked]
                placeholders = ",".join("?" for _ in candidate_ids)
                with database.session() as conn:
                    ann_rows = conn.execute(
                        f"SELECT {_COLUMNS}, u.embedding FROM units u"
                        f" WHERE u.id IN ({placeholders})",
                        candidate_ids,
                    ).fetchall()
                rescored: list[tuple[float, sqlite3.Row]] = []
                for row in ann_rows:
                    vector = np.frombuffer(row["embedding"], dtype=np.float32)
                    if vector.shape != query_vector.shape:
                        continue
                    rescored.append((float(np.dot(vector, query_vector)), row))
                rescored.sort(key=lambda item: item[0], reverse=True)
                return [_hit(row, score) for score, row in rescored[:limit]]

    with database.session() as conn:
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
