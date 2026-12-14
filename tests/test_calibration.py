"""Tests for calibration and agreement utilities."""

from __future__ import annotations

import pytest

from evidencelens.evaluate.calibration import (
    cohen_kappa,
    expected_calibration_error,
    match_quantile,
    select_selective_threshold,
    wilson_upper_bound,
)


def test_wilson_upper_bound_is_conservative() -> None:
    assert wilson_upper_bound(0, 10) > 0.1
    assert wilson_upper_bound(0, 100) < 0.1
    assert wilson_upper_bound(5, 10) > 0.5
    assert wilson_upper_bound(0, 0) == 1.0


def test_threshold_selection_separates_easy_from_hard() -> None:
    scores = [0.9] * 40 + [0.1] * 40
    errors = [False] * 40 + [True] * 40
    threshold = select_selective_threshold(scores, errors, alpha=0.1)
    assert threshold == pytest.approx(0.9)


def test_threshold_selection_returns_infinity_without_data() -> None:
    assert select_selective_threshold([], [], alpha=0.1) == float("inf")


def test_threshold_selection_abstains_when_no_bound_holds() -> None:
    assert select_selective_threshold([0.5], [True], alpha=0.01) == float("inf")


def test_threshold_length_mismatch() -> None:
    with pytest.raises(ValueError):
        select_selective_threshold([0.5], [], alpha=0.1)


def test_expected_calibration_error() -> None:
    assert expected_calibration_error([], []) == 0.0
    assert expected_calibration_error([1.0, 1.0], [True, True]) == pytest.approx(0.0)
    assert expected_calibration_error([0.9, 0.9], [True, False]) > 0.0
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [])


def test_cohen_kappa() -> None:
    assert cohen_kappa(["a", "b"], ["a", "b"]) == pytest.approx(1.0)
    assert cohen_kappa([], []) == 0.0
    assert cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])


def test_match_quantile() -> None:
    source = [0.0, 0.5, 1.0]
    target = [10.0, 20.0, 30.0]
    assert match_quantile(-1.0, source, target) == 10.0
    assert match_quantile(0.0, source, target) == 20.0
    assert match_quantile(0.5, source, target) == 20.0
    assert match_quantile(1.0, source, target) == 30.0
    with pytest.raises(ValueError):
        match_quantile(0.5, [], target)
