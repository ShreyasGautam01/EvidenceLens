"""Tests for the vector index port and exact baseline."""

from __future__ import annotations

import numpy as np
import pytest

from evidencelens.index.vector_index import ExactNumpyIndex


def test_search_orders_by_similarity() -> None:
    index = ExactNumpyIndex()
    index.add(
        ["a", "b", "c"],
        np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32),
    )
    results = index.search(np.asarray([1.0, 0.0], dtype=np.float32), 2)
    assert [unit_id for unit_id, _ in results] == ["a", "c"]


def test_empty_index_returns_nothing() -> None:
    assert ExactNumpyIndex().search(np.asarray([1.0], dtype=np.float32), 5) == []


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        ExactNumpyIndex().add(["a"], np.zeros((2, 2), dtype=np.float32))


def test_accumulates_batches() -> None:
    index = ExactNumpyIndex()
    index.add(["a"], np.asarray([[1.0, 0.0]], dtype=np.float32))
    index.add(["b"], np.asarray([[0.0, 1.0]], dtype=np.float32))
    assert len(index.search(np.asarray([1.0, 1.0], dtype=np.float32), 5)) == 2
