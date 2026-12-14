"""Indexing service: chunk documents, embed units and persist them.

Indexing is idempotent and generation-scoped. Unit ids are namespaced by
embedding generation, so a rebuild into a new generation never overwrites
or mixes with the active one; activation happens only after the rebuild
succeeds.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from evidencelens.errors import IndexingError
from evidencelens.index.chunker import Chunk, chunk_document
from evidencelens.index.embedding import Embedder
from evidencelens.index.generations import (
    activate_generation,
    active_generation,
    bump_units_revision,
    ensure_generation,
    get_generation,
    record_dimension,
)
from evidencelens.ingest.pages import PageMap
from evidencelens.models.document import PersistedBlock, Section, utc_now
from evidencelens.store.database import Database
from evidencelens.utils.hashing import stable_id


@dataclass(frozen=True)
class IndexResult:
    """Outcome of indexing one document."""

    document_id: str
    generation_id: str | None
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

    def index_document(self, document_id: str, *, generation_id: str | None = None) -> IndexResult:
        """Index one document into a generation (the active one by default)."""
        with self._database.session() as conn:
            document = conn.execute(
                "SELECT id, content, page_map_json FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                raise IndexingError(f"document not found: {document_id}")

            if generation_id is None:
                if self._embedder is None:
                    active = active_generation(conn)
                    generation_id = active.id if active is not None else None
                else:
                    generation, _ = ensure_generation(conn, self._embedder.config, rebuild=False)
                    generation_id = generation.id
            elif get_generation(conn, generation_id) is None:
                raise IndexingError(f"unknown index generation: {generation_id}")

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
            blocks = tuple(
                PersistedBlock(
                    id=row["id"],
                    document_id=row["document_id"],
                    section_id=row["section_id"],
                    ordinal=row["ordinal"],
                    kind=row["kind"],
                    text=row["text"],
                    char_start=row["char_start"],
                    char_end=row["char_end"],
                    page_start=row["page_start"],
                    page_end=row["page_end"],
                )
                for row in conn.execute(
                    "SELECT * FROM blocks WHERE document_id = ? ORDER BY ordinal",
                    (document_id,),
                )
            )
            chunks = chunk_document(
                document_id=document_id,
                content=content,
                sections=sections,
                target_tokens=self._target_tokens,
                blocks=blocks,
                page_map=PageMap.from_json(document["page_map_json"]),
            )

            # Namespace unit ids by generation so two generations can
            # coexist during a rebuild.
            generation_key = generation_id or "none"
            chunks = tuple(
                replace(chunk, id=stable_id("unit", generation_key, chunk.id)) for chunk in chunks
            )

            existing = {
                str(row["id"]): (
                    row["embedding"],
                    str(row["embedding_model"]) if row["embedding_model"] else None,
                )
                for row in conn.execute(
                    "SELECT id, embedding, embedding_model FROM units"
                    " WHERE document_id = ? AND generation_id IS ?",
                    (document_id, generation_id),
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

            conn.execute(
                "DELETE FROM units WHERE document_id = ? AND generation_id IS ?",
                (document_id, generation_id),
            )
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
                    "  embedding, embedding_model, created_at, generation_id)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                        generation_id,
                    ),
                )

            if vectors and generation_id is not None:
                record_dimension(conn, generation_id, len(vectors[0]))
            if generation_id is not None:
                bump_units_revision(conn, generation_id)

        return IndexResult(
            document_id=document_id,
            generation_id=generation_id,
            units=len(chunks),
            embedded=len(pending) if self._embedder is not None else 0,
            reused=reused,
        )

    def index_all(self, *, rebuild: bool = False) -> list[IndexResult]:
        """Index every document, optionally rebuilding into a new generation."""
        with self._database.session() as conn:
            document_ids = [
                str(row["id"])
                for row in conn.execute("SELECT id FROM documents ORDER BY ingested_at")
            ]
            if self._embedder is None:
                active = active_generation(conn)
                target_id = active.id if active is not None else None
            else:
                target, _ = ensure_generation(conn, self._embedder.config, rebuild=rebuild)
                target_id = target.id

        results = [
            self.index_document(document_id, generation_id=target_id)
            for document_id in document_ids
        ]

        # Activate only after every document succeeded; prune superseded
        # units so FTS statistics are not polluted by dead generations.
        if target_id is not None:
            with self._database.session() as conn:
                activate_generation(conn, target_id)
        return results
