"""Embedding index generations.

Vectors from different embedding configurations must never be compared.
A generation records one configuration; units belong to exactly one
generation and only the active generation is queried. A rebuild into a new
generation leaves the old one active and complete until the new one is
finished and activated in a single transaction.
"""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import dataclass

from evidencelens.errors import IndexingError
from evidencelens.index.embedding import EmbeddingConfig
from evidencelens.models.document import utc_now
from evidencelens.store.database import Database
from evidencelens.utils.hashing import stable_id


@dataclass(frozen=True)
class IndexGeneration:
    """One embedding configuration and its activation state."""

    id: str
    config_hash: str
    embedding_model: str
    model_revision: str | None
    dimension: int | None
    normalization: str
    created_at: str
    is_active: bool
    units_revision: int = 0


def _from_row(row: sqlite3.Row) -> IndexGeneration:
    return IndexGeneration(
        id=str(row["id"]),
        config_hash=str(row["config_hash"]),
        embedding_model=str(row["embedding_model"]),
        model_revision=row["model_revision"],
        dimension=row["dimension"],
        normalization=str(row["normalization"]),
        created_at=str(row["created_at"]),
        is_active=bool(row["is_active"]),
        units_revision=int(row["units_revision"]),
    )


def active_generation(conn: sqlite3.Connection) -> IndexGeneration | None:
    """The generation currently serving queries, if any."""
    row = conn.execute(
        "SELECT * FROM index_generations WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    return _from_row(row) if row is not None else None


def get_generation(conn: sqlite3.Connection, generation_id: str) -> IndexGeneration | None:
    row = conn.execute("SELECT * FROM index_generations WHERE id = ?", (generation_id,)).fetchone()
    return _from_row(row) if row is not None else None


def _get_or_create(
    conn: sqlite3.Connection, config: EmbeddingConfig, *, is_active: bool
) -> IndexGeneration:
    digest = config.config_hash()
    row = conn.execute(
        "SELECT * FROM index_generations WHERE config_hash = ?", (digest,)
    ).fetchone()
    if row is not None:
        return _from_row(row)

    generation_id = stable_id("gen", digest)
    created_at = utc_now().isoformat()
    conn.execute(
        "INSERT INTO index_generations"
        " (id, config_hash, embedding_model, model_revision, dimension,"
        "  normalization, created_at, is_active)"
        " VALUES (?, ?, ?, ?, NULL, ?, ?, ?)",
        (
            generation_id,
            digest,
            config.model,
            config.revision,
            config.normalization,
            created_at,
            1 if is_active else 0,
        ),
    )
    return IndexGeneration(
        id=generation_id,
        config_hash=digest,
        embedding_model=config.model,
        model_revision=config.revision,
        dimension=None,
        normalization=config.normalization,
        created_at=created_at,
        is_active=is_active,
    )


def ensure_generation(
    conn: sqlite3.Connection, config: EmbeddingConfig, *, rebuild: bool = False
) -> tuple[IndexGeneration, bool]:
    """Resolve the generation for a run.

    Returns ``(generation, activate_at_end)``. Without a rebuild, a changed
    configuration is a hard error rather than a silent index mix. With a
    rebuild, a new inactive generation is returned and the caller activates
    it only after every document has been indexed.
    """
    active = active_generation(conn)
    if active is not None and active.config_hash == config.config_hash():
        return active, False
    if active is None:
        return _get_or_create(conn, config, is_active=True), False
    if not rebuild:
        raise IndexingError(
            "embedding configuration changed since the index was built;"
            " run 'evidencelens index --rebuild'"
        )
    return _get_or_create(conn, config, is_active=False), True


def activate_generation(
    conn: sqlite3.Connection, generation_id: str, *, prune: bool = True
) -> None:
    """Make a generation active, optionally deleting superseded units."""
    conn.execute("UPDATE index_generations SET is_active = 0 WHERE is_active = 1")
    conn.execute("UPDATE index_generations SET is_active = 1 WHERE id = ?", (generation_id,))
    if prune:
        conn.execute("DELETE FROM units WHERE generation_id IS NOT ?", (generation_id,))


def record_dimension(conn: sqlite3.Connection, generation_id: str, dimension: int) -> None:
    """Record the discovered vector dimension for diagnostics."""
    conn.execute(
        "UPDATE index_generations SET dimension = ? WHERE id = ? AND dimension IS NULL",
        (dimension, generation_id),
    )


def bump_units_revision(conn: sqlite3.Connection, generation_id: str) -> None:
    """Invalidate any ANN artifact for a generation after a unit write."""
    conn.execute(
        "UPDATE index_generations SET units_revision = units_revision + 1 WHERE id = ?",
        (generation_id,),
    )


@dataclass(frozen=True)
class GcResult:
    """What a garbage-collection pass removed."""

    removed_units: int
    removed_artifacts: int


def collect_garbage(database: Database) -> GcResult:
    """Delete units and ANN artifacts not owned by the active generation."""
    with database.session() as conn:
        active = active_generation(conn)
        if active is None:
            raise IndexingError("no active index generation; run 'evidencelens index'")
        cursor = conn.execute("DELETE FROM units WHERE generation_id IS NOT ?", (active.id,))
        removed_units = max(cursor.rowcount, 0)
        inactive = [
            str(row["id"])
            for row in conn.execute("SELECT id FROM index_generations WHERE id != ?", (active.id,))
        ]

    removed_artifacts = 0
    for generation_id in inactive:
        directory = database.index_dir / generation_id
        if directory.exists():
            shutil.rmtree(directory)
            removed_artifacts += 1
    return GcResult(removed_units=removed_units, removed_artifacts=removed_artifacts)
