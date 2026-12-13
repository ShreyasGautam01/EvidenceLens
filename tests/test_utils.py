"""Tests for content-addressing utilities."""

from __future__ import annotations

import pytest

from evidencelens.utils.hashing import content_hash, stable_id


def test_content_hash_is_sha256() -> None:
    assert content_hash("hello") == content_hash(b"hello")
    assert len(content_hash("hello")) == 64


def test_content_hash_distinguishes_inputs() -> None:
    assert content_hash("a") != content_hash("b")


def test_stable_id_is_deterministic() -> None:
    first = stable_id("doc", "paper.pdf", "v1")
    second = stable_id("doc", "paper.pdf", "v1")
    assert first == second
    assert first.startswith("doc_")
    assert len(first) == len("doc_") + 24


def test_stable_id_separates_parts() -> None:
    assert stable_id("u", "ab", "c") != stable_id("u", "a", "bc")


def test_stable_id_rejects_empty_prefix() -> None:
    with pytest.raises(ValueError):
        stable_id("", "x")
