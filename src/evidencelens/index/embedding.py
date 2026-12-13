"""Embedding providers.

The index depends on the :class:`Embedder` protocol, never on a concrete
model. The default local adapter uses fastembed (ONNX runtime), which is
lightweight on CPU and works on Windows without a CUDA toolchain.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from fastembed import TextEmbedding


class Embedder(Protocol):
    """Anything that turns text into normalized dense vectors."""

    @property
    def model_name(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed, loaded lazily."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: TextEmbedding | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for vector in self._ensure_model().embed(list(texts)):
            array = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(array))
            if norm > 0:
                array = array / norm
            vectors.append(array.tolist())
        return vectors
