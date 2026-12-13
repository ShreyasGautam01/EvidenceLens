"""Tests for the opt-in LLM cache."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.generate.cache import CachingLLM
from evidencelens.generate.llm import Message
from evidencelens.store.database import Database
from tests.fakes import ScriptedLLM


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "data" / "evidencelens.db")
    database.initialize()
    return database


def test_cache_hit_skips_inner_call(database: Database) -> None:
    inner = ScriptedLLM(["first"])
    cached = CachingLLM(inner, database)
    messages = [Message("user", "hi")]

    assert cached.complete(messages) == "first"
    assert cached.complete(messages) == "first"

    assert len(inner.calls) == 1
    assert cached.hits == 1
    assert cached.misses == 1


def test_cache_key_depends_on_messages(database: Database) -> None:
    inner = ScriptedLLM(["a", "b"])
    cached = CachingLLM(inner, database)

    assert cached.complete([Message("user", "one")]) == "a"
    assert cached.complete([Message("user", "two")]) == "b"
    assert len(inner.calls) == 2


def test_cache_persists_across_instances(database: Database) -> None:
    messages = [Message("user", "hi")]
    CachingLLM(ScriptedLLM(["first"]), database).complete(messages)

    second_inner = ScriptedLLM([])
    assert CachingLLM(second_inner, database).complete(messages) == "first"
    assert second_inner.calls == []
