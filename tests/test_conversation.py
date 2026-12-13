"""Tests for conversation state and follow-up rewriting."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.reason.conversation import (
    ConversationStore,
    HeuristicRewriter,
    LLMRewriter,
    Turn,
)
from evidencelens.store.database import Database
from tests.fakes import ScriptedLLM


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def test_create_append_and_history(database: Database) -> None:
    store = ConversationStore(database)
    conversation_id = store.create()
    assert store.exists(conversation_id)
    assert store.history(conversation_id) == []

    store.append(conversation_id, "first question", "first answer", "trc_1")
    store.append(conversation_id, "second question", "second answer", "trc_2")

    history = store.history(conversation_id)
    assert [turn.question for turn in history] == ["first question", "second question"]
    assert history[1].answer == "second answer"


def test_missing_conversation(database: Database) -> None:
    assert not ConversationStore(database).exists("conv_missing")


def test_heuristic_rewriter_adds_context_for_follow_up() -> None:
    history = [Turn("What is hybrid retrieval?", "It fuses lexical and dense signals.")]
    rewritten = HeuristicRewriter().rewrite("what about reranking?", history)
    assert "what about reranking?" in rewritten
    assert "Previous question: What is hybrid retrieval?" in rewritten
    assert "It fuses lexical and dense signals." in rewritten


def test_heuristic_rewriter_leaves_standalone_question_alone() -> None:
    history = [Turn("previous question", "previous answer")]
    assert HeuristicRewriter().rewrite("How does BM25 work?", history) == "How does BM25 work?"


def test_heuristic_rewriter_without_history() -> None:
    assert HeuristicRewriter().rewrite("what about it?", []) == "what about it?"


def test_llm_rewriter_uses_model() -> None:
    llm = ScriptedLLM(["What is the reranking precision?"])
    rewritten = LLMRewriter(llm).rewrite(
        "what about the second one?",
        [Turn("What is reranking?", "It improves precision.")],
    )
    assert rewritten == "What is the reranking precision?"
    assert len(llm.calls) == 1


def test_llm_rewriter_falls_back_on_failure() -> None:
    question = "what about the second one?"
    assert LLMRewriter(ScriptedLLM([])).rewrite(question, [Turn("q", "a")]) == question
