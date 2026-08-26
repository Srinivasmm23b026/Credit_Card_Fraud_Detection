"""Tests for the metric, threshold, and lift machinery.

These are the numbers the whole project is judged on, so they are tested against
hand-computed values rather than against another library call.
"""

from __future__ import annotations

import numpy as np
import pytest

from fraud_detection.config import CostConfig, ThresholdConfig
from fraud_detection.evaluation.metrics import (
    compute_metrics,
    expected_cost,
    paired_bootstrap_lift,
    relative_lift,
    select_threshold,
)


@pytest.fixture
def toy() -> tuple[np.ndarray, np.ndarray]:
    truth = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 1])
    proba = np.array([0.02, 0.10, 0.30, 0.55, 0.95, 0.80, 0.60, 0.05, 0.01, 0.20])
    return truth, proba


def test_confusion_counts_are_exact(toy) -> None:
    truth, proba = toy
    metrics = compute_metrics(truth, proba, threshold=0.5)
    # At 0.5: flagged = indices 3 (FP), 4, 5, 6 (TP). Index 9 (0.20) is a FN.
    assert metrics.true_positives == 3
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.true_negatives == 5
    assert metrics.precision == pytest.approx(3 / 4)
    assert metrics.recall == pytest.approx(3 / 4)
    assert metrics.f1 == pytest.approx(0.75)
    assert metrics.n_alerts == 4
    assert metrics.alert_rate == pytest.approx(0.4)


def test_threshold_is_inclusive(toy) -> None:
    truth, proba = toy
    # A row exactly at the threshold is flagged (>=), not passed.
    assert compute_metrics(truth, proba, threshold=0.60).true_positives == 3
    assert compute_metrics(truth, proba, threshold=0.61).true_positives == 2


def test_invalid_threshold_is_rejected(toy) -> None:
    truth, proba = toy
    with pytest.raises(ValueError, match=r"threshold must be in \[0, 1\]"):
        compute_metrics(truth, proba, threshold=1.5)


def test_probability_range_is_validated(toy) -> None:
    truth, _ = toy
    with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
        compute_metrics(truth, np.full(len(truth), 1.7), threshold=0.5)


def test_single_class_truth_is_rejected() -> None:
    with pytest.raises(ValueError, match="single class"):
        compute_metrics(np.zeros(5, dtype=int), np.linspace(0, 1, 5), threshold=0.5)


def test_shape_mismatch_is_rejected(toy) -> None:
    truth, proba = toy
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_metrics(truth, proba[:-1], threshold=0.5)


def test_expected_cost_uses_transaction_amounts(toy) -> None:
    truth, proba = toy
    amounts = np.array([10.0, 10, 10, 10, 100, 200, 300, 10, 10, 500])
    predictions = (proba >= 0.5).astype(int)
    # One false positive at 5.0, one false negative worth 500.
    cost = expected_cost(truth, predictions, amounts, CostConfig(cost_per_false_positive=5.0))
    assert cost == pytest.approx(505.0)


def test_expected_cost_flat_mode(toy) -> None:
    truth, proba = toy
    predictions = (proba >= 0.5).astype(int)
    cost = expected_cost(
        truth,
        predictions,
        None,
        CostConfig(
            cost_per_false_positive=5.0,
            false_negative_cost_is_amount=False,
            cost_per_false_negative=150.0,
        ),
    )
    assert cost == pytest.approx(5.0 + 150.0)


def test_expected_cost_requires_amounts_when_configured(toy) -> None:
    truth, proba = toy
    with pytest.raises(ValueError, match="no amounts"):
        expected_cost(truth, (proba >= 0.5).astype(int), None, CostConfig())


def test_amount_recall_is_value_weighted(toy) -> None:
    truth, proba = toy
    amounts = np.array([10.0, 10, 10, 10, 100, 200, 300, 10, 10, 500])
    metrics = compute_metrics(truth, proba, threshold=0.5, amounts=amounts)
    # Caught 100 + 200 + 300 of 1100 total fraudulent value.
    assert metrics.amount_recall == pytest.approx(600 / 1100)


def test_threshold_selection_maximises_f1(toy) -> None:
    truth, proba = toy
    chosen = select_threshold(truth, proba, ThresholdConfig(objective="f1"))
    metrics = compute_metrics(truth, proba, threshold=chosen)
    # A grid search must not beat the selected threshold.
    grid_best = max(
        compute_metrics(truth, proba, threshold=candidate).f1
        for candidate in np.linspace(0.01, 0.99, 99)
    )
    assert metrics.f1 >= grid_best - 1e-9


def test_fixed_threshold_is_returned_verbatim(toy) -> None:
    truth, proba = toy
    chosen = select_threshold(
        truth, proba, ThresholdConfig(objective="fixed", fixed_value=0.42)
    )
    assert chosen == pytest.approx(0.42)


def test_cost_threshold_minimises_cost(toy) -> None:
    truth, proba = toy
    amounts = np.array([10.0, 10, 10, 10, 100, 200, 300, 10, 10, 500])
    chosen = select_threshold(
        truth, proba, ThresholdConfig(objective="cost"), amounts, CostConfig()
    )
    chosen_cost = compute_metrics(
        truth, proba, threshold=chosen, amounts=amounts
    ).expected_cost
    grid_best = min(
        compute_metrics(truth, proba, threshold=candidate, amounts=amounts).expected_cost
        for candidate in np.linspace(0.01, 0.99, 99)
    )
    assert chosen_cost <= grid_best + 1e-9


def test_relative_lift_arithmetic() -> None:
    assert relative_lift(0.88, 0.80) == pytest.approx(10.0)
    assert relative_lift(0.72, 0.80) == pytest.approx(-10.0)
    assert np.isnan(relative_lift(0.5, 0.0))


def test_paired_bootstrap_reports_interval(toy) -> None:
    truth, proba = toy
    weaker = np.clip(proba - 0.15, 0.0, 1.0)
    result = paired_bootstrap_lift(
        truth, proba, weaker, 0.5, 0.5, metric="f1", n_bootstrap=100
    )
    assert result["ci_low"] <= result["lift_pct"] <= result["ci_high"] or np.isnan(
        result["ci_low"]
    )
    assert 0.0 <= result["win_rate"] <= 1.0


def test_paired_bootstrap_rejects_unknown_metric(toy) -> None:
    truth, proba = toy
    with pytest.raises(ValueError, match="Unknown metric"):
        paired_bootstrap_lift(
            truth, proba, proba, 0.5, 0.5, metric="accuracy", n_bootstrap=5  # type: ignore[arg-type]
        )
