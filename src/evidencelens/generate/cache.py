"""Opt-in LLM response cache.

Exact-match caching keyed by model, profile, messages and sampling
parameters makes repeated questions and evaluation runs cheaper and
reproducible. It is opt-in because it hides nondeterminism, which is
sometimes exactly what you want to measure.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from evidencelens.generate.llm import LLM, Message
from evidencelens.generate.profiles import ReasoningEffort
from evidencelens.models.document import utc_now
from evidencelens.store.database import Database
from evidencelens.utils.hashing import content_hash


class CachingLLM:
    """Wrap an LLM with a SQLite-backed exact-match cache."""

    def __init__(self, inner: LLM, database: Database) -> None:
        self._inner = inner
        self._database = database
        self.hits = 0
        self.misses = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def _key(
        self,
        messages: Sequence[Message],
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: ReasoningEffort | None,
    ) -> str:
        canonical = json.dumps(
            {
                "model": self._inner.model_name,
                "profile": getattr(self._inner, "profile_name", ""),
                "messages": [[message.role, message.content] for message in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return content_hash(canonical)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str:
        key = self._key(messages, temperature, max_tokens, reasoning_effort)
        with self._database.session() as conn:
            row = conn.execute("SELECT response FROM llm_cache WHERE key = ?", (key,)).fetchone()
        if row is not None:
            self.hits += 1
            return str(row["response"])

        self.misses += 1
        response = self._inner.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        with self._database.session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, model, response, created_at)"
                " VALUES (?, ?, ?, ?)",
                (key, self._inner.model_name, response, utc_now().isoformat()),
            )
        return response
