"""Embedding providers and embedding-configuration identity.

The index depends on the :class:`Embedder` protocol, never on a concrete
model. ``EmbeddingConfig`` identifies the vector space a model produces:
vectors from different configurations must never be compared.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from fastembed import TextEmbedding

from evidencelens.utils.hashing import content_hash


@dataclass(frozen=True)
class EmbeddingConfig:
    """Identity of an embedding space.

    The dimension is deliberately excluded: it is discovered after the first
    embedding and stored for validation, but it is not part of the identity
    (changing normalization or prefixes changes the space even at the same
    dimension).
    """

    model: str
    revision: str | None = None
    normalization: str = "l2"
    query_prefix: str = ""
    document_prefix: str = ""

    def config_hash(self) -> str:
        canonical = json.dumps(
            {
                "model": self.model,
                "revision": self.revision,
                "normalization": self.normalization,
                "query_prefix": self.query_prefix,
                "document_prefix": self.document_prefix,
            },
            sort_keys=True,
        )
        return content_hash(canonical)


class Embedder(Protocol):
    """Anything that turns text into normalized dense vectors."""

    @property
    def model_name(self) -> str: ...

    @property
    def config(self) -> EmbeddingConfig: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed, loaded lazily."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: TextEmbedding | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def config(self) -> EmbeddingConfig:
        return EmbeddingConfig(model=self._model_name)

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
