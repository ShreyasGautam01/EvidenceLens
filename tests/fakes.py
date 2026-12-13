"""Deterministic test doubles.

These are plumbing test doubles, not quality models: they make retrieval
behavior predictable without downloading a real embedding model in CI.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


class BagOfWordsEmbedder:
    """Lexical-overlap embedder over a fixed vocabulary."""

    def __init__(self, vocabulary: Sequence[str]) -> None:
        self._index = {token: position for position, token in enumerate(vocabulary)}
        self._dimension = len(vocabulary)

    @property
    def model_name(self) -> str:
        return "test/bag-of-words"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = np.zeros(self._dimension, dtype=np.float32)
            for token in _TOKEN.findall(text.lower()):
                position = self._index.get(token)
                if position is not None:
                    vector[position] += 1.0
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vector /= norm
            vectors.append(vector.tolist())
        return vectors
