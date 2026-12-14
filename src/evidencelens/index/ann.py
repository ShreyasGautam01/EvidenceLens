"""Approximate nearest-neighbor index artifacts.

Exact search is the correctness baseline; HNSW is an optimization that must
be validated for recall loss against it (``tests/test_ann.py`` compares both
on random vectors). Artifacts live per embedding generation and are only used
when their recorded unit count and latest write timestamp match the live
generation, so a stale index can never serve results.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from evidencelens.index.generations import (
    IndexGeneration,
    active_generation,
    get_generation,
)
from evidencelens.models.document import utc_now
from evidencelens.store.database import Database

DEFAULT_M = 32
DEFAULT_EF_CONSTRUCTION = 200
DEFAULT_EF_SEARCH = 1024


@dataclass(frozen=True)
class AnnMetadata:
    """Identity and freshness information for one artifact."""

    generation_id: str
    config_hash: str
    dimension: int
    unit_count: int
    units_revision: int
    m: int
    ef_construction: int
    ef_search: int
    built_at: str


def artifact_dir(database: Database) -> Path:
    """Directory holding ANN artifacts next to the database."""
    return database.path.parent / "indexes"


# Loading a FAISS index from disk is expensive relative to a query, so the
# server keeps a few recently used artifacts in memory. Freshness is still
# checked against the database on every load.
_CACHE: dict[str, AnnIndex] = {}
_CACHE_LIMIT = 4


def _cache_put(directory: Path, ann: AnnIndex) -> None:
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[str(directory)] = ann


class AnnIndex:
    """A FAISS HNSW index plus the unit ids for its vector positions."""

    def __init__(self, index: Any, ids: list[str], metadata: AnnMetadata) -> None:
        self._index = index
        self._ids = ids
        self._metadata = metadata

    @property
    def metadata(self) -> AnnMetadata:
        return self._metadata

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self._ids or k <= 0:
            return []
        query_array = np.asarray([query], dtype=np.float32)
        scores, positions = self._index.search(query_array, min(k, len(self._ids)))
        return [
            (self._ids[int(position)], float(score))
            for position, score in zip(positions[0], scores[0], strict=True)
            if int(position) >= 0
        ]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "index.faiss"))
        (directory / "ids.json").write_text(json.dumps(self._ids), encoding="utf-8")
        (directory / "metadata.json").write_text(
            json.dumps(asdict(self._metadata)), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> AnnIndex | None:
        try:
            metadata_payload = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            ids_payload = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
            index = faiss.read_index(str(directory / "index.faiss"))
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None
        if not isinstance(metadata_payload, dict) or not isinstance(ids_payload, list):
            return None
        if not all(isinstance(item, str) for item in ids_payload):
            return None
        try:
            metadata = AnnMetadata(**metadata_payload)
        except TypeError:
            return None
        return cls(index=index, ids=ids_payload, metadata=metadata)


def build_ann_index(
    database: Database,
    generation_id: str,
    *,
    m: int = DEFAULT_M,
    ef_construction: int = DEFAULT_EF_CONSTRUCTION,
    ef_search: int = DEFAULT_EF_SEARCH,
) -> Path | None:
    """Build and persist an HNSW artifact for one generation."""
    with database.session() as conn:
        generation = get_generation(conn, generation_id)
        rows = conn.execute(
            "SELECT id, embedding FROM units"
            " WHERE generation_id = ? AND embedding IS NOT NULL ORDER BY id",
            (generation_id,),
        ).fetchall()
    if generation is None or not rows:
        return None

    ids = [str(row["id"]) for row in rows]
    matrix = np.vstack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
    dimension = int(matrix.shape[1])

    index = faiss.IndexHNSWFlat(dimension, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    index.add(matrix)

    unit_count = len(rows)
    metadata = AnnMetadata(
        generation_id=generation_id,
        config_hash=generation.config_hash,
        dimension=dimension,
        unit_count=unit_count,
        units_revision=generation.units_revision,
        m=m,
        ef_construction=ef_construction,
        ef_search=ef_search,
        built_at=utc_now().isoformat(),
    )
    directory = artifact_dir(database) / generation_id
    AnnIndex(index=index, ids=ids, metadata=metadata).save(directory)
    _CACHE.pop(str(directory), None)
    return directory


def maybe_build_ann_index(database: Database, *, min_units: int) -> Path | None:
    """Build an artifact for the active generation when it is large enough."""
    with database.session() as conn:
        generation = active_generation(conn)
        if generation is None:
            return None
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM units WHERE generation_id = ? AND embedding IS NOT NULL",
            (generation.id,),
        ).fetchone()
    if int(row["n"]) < min_units:
        return None
    return build_ann_index(database, generation.id)


def load_ann_index(database: Database, generation: IndexGeneration) -> AnnIndex | None:
    """Load an artifact only if it matches the live generation state."""
    directory = artifact_dir(database) / generation.id
    ann = _CACHE.get(str(directory))
    if ann is None:
        ann = AnnIndex.load(directory)
        if ann is None:
            return None
        _cache_put(directory, ann)
    if (
        ann.metadata.generation_id != generation.id
        or ann.metadata.config_hash != generation.config_hash
    ):
        return None
    if ann.metadata.units_revision != generation.units_revision:
        return None
    return ann
