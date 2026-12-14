"""Calibration and agreement utilities.

These support the selective-risk and judge-calibration work: choosing an
abstention threshold with a conservative error bound, measuring how well a
judge's scores align with human ratings, and quantifying annotation
agreement.

None of these is a substitute for human labels. The threshold selector gives
a conservative empirical bound, not a finite-sample conformal guarantee;
that needs an exchangeability argument and is documented as a follow-up.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def wilson_upper_bound(successes: int, total: int, *, z: float = 1.645) -> float:
    """One-sided upper confidence bound for a binomial proportion."""
    if total <= 0:
        return 1.0
    proportion = successes / total
    denominator = 1 + z * z / total
    center = proportion + z * z / (2 * total)
    margin = z * ((proportion * (1 - proportion) / total + z * z / (4 * total * total)) ** 0.5)
    return float(min(1.0, (center + margin) / denominator))


def select_selective_threshold(
    scores: Sequence[float], errors: Sequence[bool], *, alpha: float
) -> float:
    """Lowest threshold whose 95% upper-bound error rate stays within alpha.

    ``inf`` means no threshold qualifies, i.e. abstain on everything. This is
    deliberately conservative: it trades coverage for a bound that a small
    calibration set cannot fake.
    """
    if not scores:
        return float("inf")
    if len(scores) != len(errors):
        raise ValueError("scores and errors must have the same length")

    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    cumulative_errors = 0
    threshold = float("inf")
    for position, index in enumerate(order, start=1):
        cumulative_errors += 1 if errors[index] else 0
        if wilson_upper_bound(cumulative_errors, position) <= alpha:
            threshold = scores[index]
    return threshold


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], *, bins: int = 10
) -> float:
    """ECE over equal-width confidence bins."""
    if not confidences:
        return 0.0
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")

    total = len(confidences)
    error = 0.0
    for bucket in range(bins):
        low, high = bucket / bins, (bucket + 1) / bins
        members = [
            index
            for index, confidence in enumerate(confidences)
            if low <= confidence < high or (bucket == bins - 1 and confidence == 1.0)
        ]
        if not members:
            continue
        average_confidence = sum(confidences[index] for index in members) / len(members)
        accuracy = sum(1 for index in members if correct[index]) / len(members)
        error += (len(members) / total) * abs(average_confidence - accuracy)
    return error


def cohen_kappa[T](labels_a: Sequence[T], labels_b: Sequence[T]) -> float:
    """Cohen's kappa for two raters over categorical labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError("raters must label the same number of items")
    total = len(labels_a)
    if total == 0:
        return 0.0

    observed = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / total
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    chance = sum(counts_a[label] * counts_b[label] for label in set(counts_a) | set(counts_b)) / (
        total * total
    )
    return (observed - chance) / (1 - chance) if chance < 1 else 0.0


def _ecdf(values: Sequence[float], value: float) -> float:
    return sum(1 for item in values if item <= value) / len(values)


def match_quantile(value: float, source: Sequence[float], target: Sequence[float]) -> float:
    """Map a value by matching its percentile in ``source`` to ``target``.

    Ordinal-aware post-hoc calibration: it preserves the order of judge scores
    while aligning their distribution with human anchors.
    """
    if not source or not target:
        raise ValueError("source and target anchors must be non-empty")
    percentile = _ecdf(source, value)
    ordered = sorted(target)
    index = min(len(ordered) - 1, max(0, round(percentile * (len(ordered) - 1))))
    return ordered[index]
