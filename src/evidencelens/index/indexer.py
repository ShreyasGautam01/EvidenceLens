"""Indexing service: chunk documents, embed units and persist them.

Indexing is idempotent. Unit ids are content-addressed, so re-indexing an
unchanged document reuses existing embeddings instead of recomputing them,
and a changed document replaces its units atomically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evidencelens.errors import IndexingError
from evidencelens.index.chunker import Chunk, chunk_document
from evidencelens.index.embedding import Embedder
from evidencelens.models.document import Section, utc_now
from evidencelens.store.database import Database


@dataclass(frozen=True)
class IndexResult:
    """Outcome of indexing one document."""

    document_id: str
    units: int
    embedded: int
    reused: int


def embedding_text(chunk: Chunk) -> str:
    """Text given to the embedding model: breadcrumb context plus content."""
    if chunk.breadcrumb:
        return f"{chunk.breadcrumb}\n\n{chunk.text}"
    return chunk.text


class Indexer:
    """Builds and maintains the unit index for documents."""

    def __init__(
        self,
        database: Database,
        embedder: Embedder | None = None,
        target_tokens: int = 320,
    ) -> None:
        self._database = database
        self._embedder = embedder
        self._target_tokens = target_tokens

    def index_document(self, document_id: str) -> IndexResult:
        with self._database.session() as conn:
            document = conn.execute(
                "SELECT id, content FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if document is None:
                raise IndexingError(f"document not found: {document_id}")
            sections = tuple(
                Section(
                    id=row["id"],
                    document_id=row["document_id"],
                    parent_id=row["parent_id"],
                    ordinal=row["ordinal"],
                    level=row["level"],
                    title=row["title"],
                    path=row["path"],
                    char_start=row["char_start"],
                    char_end=row["char_end"],
                    page_start=row["page_start"],
                    page_end=row["page_end"],
                )
                for row in conn.execute(
                    "SELECT * FROM sections WHERE document_id = ? ORDER BY char_start",
                    (document_id,),
                )
            )
            content = str(document["content"] or "")
            chunks = chunk_document(
                document_id=document_id,
                content=content,
                sections=sections,
                target_tokens=self._target_tokens,
            )

            existing = {
                str(row["id"]): (
                    row["embedding"],
                    str(row["embedding_model"]) if row["embedding_model"] else None,
                )
                for row in conn.execute(
                    "SELECT id, embedding, embedding_model FROM units WHERE document_id = ?",
                    (document_id,),
                )
            }
            current_model = self._embedder.model_name if self._embedder is not None else None

            def reusable(chunk: Chunk) -> bool:
                entry = existing.get(chunk.id)
                if entry is None or entry[0] is None:
                    return False
                return current_model is None or entry[1] == current_model

            pending = [chunk for chunk in chunks if not reusable(chunk)]
            vectors: list[list[float]] = []
            if pending and self._embedder is not None:
                vectors = self._embedder.embed([embedding_text(chunk) for chunk in pending])
                if len(vectors) != len(pending):
                    raise IndexingError(
                        f"embedder returned {len(vectors)} vectors for {len(pending)} texts"
                    )
            vector_by_id: dict[str, list[float]] = {}
            if self._embedder is not None:
                vector_by_id = {
                    chunk.id: vector for chunk, vector in zip(pending, vectors, strict=True)
                }

            conn.execute("DELETE FROM units WHERE document_id = ?", (document_id,))
            now = utc_now().isoformat()
            reused = 0
            for chunk in chunks:
                blob: bytes | None
                model: str | None
                if chunk.id in vector_by_id:
                    blob = np.asarray(vector_by_id[chunk.id], dtype=np.float32).tobytes()
                    model = current_model
                else:
                    blob, model = existing.get(chunk.id, (None, None))
                    if blob is not None:
                        reused += 1
                conn.execute(
                    "INSERT INTO units"
                    " (id, document_id, section_id, ordinal, kind, text, breadcrumb,"
                    "  char_start, char_end, page_start, page_end, token_count,"
                    "  embedding, embedding_model, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.section_id,
                        chunk.ordinal,
                        chunk.kind.value,
                        chunk.text,
                        chunk.breadcrumb,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.token_count,
                        blob,
                        model,
                        now,
                    ),
                )

        return IndexResult(
            document_id=document_id,
            units=len(chunks),
            embedded=len(pending) if self._embedder is not None else 0,
            reused=reused,
        )

    def index_all(self) -> list[IndexResult]:
        """Index every ingested document."""
        with self._database.session() as conn:
            document_ids = [
                str(row["id"])
                for row in conn.execute("SELECT id FROM documents ORDER BY ingested_at")
            ]
        return [self.index_document(document_id) for document_id in document_ids]
