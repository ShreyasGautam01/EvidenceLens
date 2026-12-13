"""Vector index port and the exact baseline implementation.

Exact search is the correctness reference: any approximate index must be
compared against it for recall loss before adoption. The port exists so
that comparison is a configuration change, not a rewrite.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class VectorIndex(Protocol):
    """Minimal nearest-neighbor contract."""

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None: ...

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]: ...


class ExactNumpyIndex:
    """Brute-force cosine index over normalized vectors."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        self._ids.extend(ids)
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self._matrix is None or not self._ids:
            return []
        scores = self._matrix @ query
        top = np.argsort(-scores)[:k]
        return [(self._ids[int(index)], float(scores[int(index)])) for index in top]
