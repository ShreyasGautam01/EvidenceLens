"""Cross-encoder reranking.

The cross-encoder sees query and passage together, which is much more
precise than comparing independently computed embeddings, at the cost of
one forward pass per candidate. It therefore runs only on the fused
top-N, never on the whole corpus.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker(Protocol):
    """Anything that scores documents against a query."""

    @property
    def model_name(self) -> str: ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Local ONNX cross-encoder via fastembed, loaded lazily."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: TextCrossEncoder | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_model(self) -> TextCrossEncoder:
        if self._model is None:
            self._model = TextCrossEncoder(model_name=self._model_name)
        return self._model

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        return [float(score) for score in self._ensure_model().rerank(query, list(documents))]
