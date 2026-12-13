"""Deterministic test doubles.

These are plumbing test doubles, not quality models: they make retrieval
behavior predictable without downloading a real embedding model in CI.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from evidencelens.generate.llm import Message
from evidencelens.generate.profiles import ReasoningEffort
from evidencelens.index.embedding import EmbeddingConfig

_TOKEN = re.compile(r"[a-z0-9]+")


class BagOfWordsEmbedder:
    """Lexical-overlap embedder over a fixed vocabulary."""

    def __init__(self, vocabulary: Sequence[str]) -> None:
        self._index = {token: position for position, token in enumerate(vocabulary)}
        self._dimension = len(vocabulary)

    @property
    def model_name(self) -> str:
        return "test/bag-of-words"

    @property
    def config(self) -> EmbeddingConfig:
        return EmbeddingConfig(model=self.model_name)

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


class ScriptedLLM:
    """LLM double that returns canned responses and records its prompts."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    @property
    def model_name(self) -> str:
        return "test/scripted"

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("no scripted response left")
        return self._responses.pop(0)


class KeywordReranker:
    """Reranker double scoring by query/passage token overlap."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_name(self) -> str:
        return "test/keyword"

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        self.calls.append((query, list(documents)))
        query_tokens = set(_TOKEN.findall(query.lower()))
        return [
            float(len(query_tokens & set(_TOKEN.findall(document.lower()))))
            for document in documents
        ]
