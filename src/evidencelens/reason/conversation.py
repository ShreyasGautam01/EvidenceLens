"""Conversation state and follow-up query rewriting.

A follow-up like "what about the second one?" is meaningless without the
previous turns. The store persists turns; the rewriter turns the follow-up
into a standalone query before planning and retrieval. Both are ports so
an LLM rewriter can replace the deterministic one without touching the
answer pipeline.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from evidencelens.generate.llm import LLM, Message
from evidencelens.models.document import utc_now
from evidencelens.store.database import Database


@dataclass(frozen=True)
class Turn:
    """One question/answer pair from a conversation."""

    question: str
    answer: str | None = None


class ConversationStore:
    """SQLite-backed conversation history."""

    def __init__(self, database: Database) -> None:
        self._database = database

    def create(self) -> str:
        conversation_id = f"conv_{uuid.uuid4().hex[:24]}"
        with self._database.session() as conn:
            conn.execute(
                "INSERT INTO conversations (id, created_at) VALUES (?, ?)",
                (conversation_id, utc_now().isoformat()),
            )
        return conversation_id

    def exists(self, conversation_id: str) -> bool:
        with self._database.session() as conn:
            row = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return row is not None

    def history(self, conversation_id: str, *, limit: int = 5) -> list[Turn]:
        """The most recent turns, oldest first."""
        with self._database.session() as conn:
            rows = conn.execute(
                "SELECT question, answer FROM conversation_turns"
                " WHERE conversation_id = ? ORDER BY created_at DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [Turn(str(row["question"]), row["answer"]) for row in reversed(rows)]

    def append(
        self,
        conversation_id: str,
        question: str,
        answer: str | None,
        trace_id: str | None,
    ) -> None:
        with self._database.session() as conn:
            conn.execute(
                "INSERT INTO conversation_turns"
                " (id, conversation_id, question, answer, trace_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    f"turn_{uuid.uuid4().hex[:24]}",
                    conversation_id,
                    question,
                    answer,
                    trace_id,
                    utc_now().isoformat(),
                ),
            )


class QueryRewriter(Protocol):
    """Anything that resolves a follow-up into a standalone question."""

    def rewrite(self, question: str, history: Sequence[Turn]) -> str: ...


_FOLLOW_UP = re.compile(
    r"^(what about|and what about|how about|and\b|which one"
    r"|the (first|second|third|last)\b|that\b|it\b)",
    re.IGNORECASE,
)
_REFERENCE_MARKERS = ("previous", "earlier", "above", "the last answer")


class HeuristicRewriter:
    """Deterministic follow-up resolution by carrying the last turn forward."""

    def rewrite(self, question: str, history: Sequence[Turn]) -> str:
        if not history:
            return question
        lowered = question.lower()
        is_follow_up = bool(_FOLLOW_UP.search(lowered)) or any(
            marker in lowered for marker in _REFERENCE_MARKERS
        )
        if not is_follow_up:
            return question
        last = history[-1]
        context = f"Previous question: {last.question}"
        if last.answer:
            context += f"\nPrevious answer: {last.answer[:600]}"
        return f"{question}\n\n{context}"


class LLMRewriter:
    """Rewrite follow-ups with a language model, falling back to the original."""

    _PROMPT = (
        "Rewrite the follow-up as a standalone search question. "
        "Return only the rewritten question, no explanation."
    )

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def rewrite(self, question: str, history: Sequence[Turn]) -> str:
        if not history:
            return question
        transcript = "\n".join(
            f"Q: {turn.question}\nA: {(turn.answer or '')[:400]}" for turn in history[-3:]
        )
        prompt = f"Conversation:\n{transcript}\n\nFollow-up: {question}"
        try:
            rewritten = self._llm.complete(
                [Message("system", self._PROMPT), Message("user", prompt)],
                max_tokens=120,
            )
        except Exception:
            return question
        return rewritten.strip() or question
