r"""Phase 5a - Metrics that survive a 1:577 imbalance.

Why accuracy and ROC-AUC are not reported as headline numbers
=============================================================

**Accuracy.** Predicting "legitimate" for every row scores 99.83 %. Any metric a
constant function can win is not a metric, it is a formality.

**ROC-AUC.** The ROC curve plots recall against the false-positive rate
:math:`FPR = FP / (FP + TN)`. With :math:`TN \approx 284{,}000`, thousands of
false positives move :math:`FPR` by barely a percentage point, so the curve
looks excellent while the alert queue is full of noise. ROC-AUC is reported here
for continuity with the literature, but it is never the deciding number.

**PR-AUC (average precision).** The precision-recall curve plots
:math:`P = TP/(TP+FP)` against :math:`R = TP/(TP+FN)`. Both quantities are
computed *without* :math:`TN`, so the metric is blind to the vast negative mass
and every false positive is felt. Its baseline is the positive rate itself
(0.0017 here) rather than 0.5, so the headroom is real. Average precision
computes it as the step-wise sum

.. math::
    \text{AP} = \sum_n (R_n - R_{n-1}) P_n

which - unlike a trapezoidal integration of the PR curve - does not
interpolate over regions the classifier cannot actually reach.

Threshold selection is part of the model
----------------------------------------
A probability ranking becomes a decision only after a threshold is applied, and
0.5 is arbitrary for a class-weighted model. The threshold is therefore treated
as a fitted parameter: chosen on **out-of-fold training predictions**, then
frozen before the test set is touched. Choosing it on test data is the most
common way fraud benchmarks quietly overstate themselves.

Business-facing metrics
-----------------------
``expected_cost``
    :math:`\text{cost} = c_{FP}\,|FP| + \sum_{i \in FN} \text{amount}_i`. A
    missed fraud costs what it was worth; a false positive costs a review. This
    is the number an operations team actually optimises.
``amount_recall``
    Fraction of *fraudulent value* caught, as opposed to fraction of fraudulent
    *transactions*. Catching 80 % of frauds that account for 40 % of the loss is
    a materially different outcome from the reverse.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_detection.config import CostConfig, ThresholdConfig
from fraud_detection.logging_utils import get_logger

logger = get_logger(__name__)

MetricName = Literal["precision", "recall", "f1", "pr_auc", "roc_auc", "mcc"]


@dataclass(frozen=True)
class ClassificationMetrics:
    """Every headline number for one model at one threshold.

    Attributes:
        model_key: Registry key of the scored model.
        split: ``"oof"`` (out-of-fold training) or ``"test"``.
        threshold: Decision threshold applied to the positive-class probability.
        precision: :math:`TP/(TP+FP)` - share of alerts that are real fraud.
        recall: :math:`TP/(TP+FN)` - share of fraud caught.
        f1: Harmonic mean of precision and recall.
        pr_auc: Average precision; threshold-free ranking quality.
        roc_auc: Area under the ROC curve; reported for continuity only.
        mcc: Matthews correlation coefficient; uses all four cells and is the
            most honest single number under severe imbalance.
        true_positives: Fraud caught.
        false_positives: Legitimate transactions blocked.
        true_negatives: Legitimate transactions passed.
        false_negatives: Fraud missed.
        n_alerts: Rows flagged positive.
        alert_rate: ``n_alerts / n``, the operational review volume.
        expected_cost: Business cost under the configured cost model.
        amount_recall: Fraction of fraudulent value recovered.
        n_samples: Rows scored.
    """

    model_key: str
    split: str
    threshold: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float
    mcc: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    n_alerts: int
    alert_rate: float
    expected_cost: float
    amount_recall: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        """Return the metrics as a plain dictionary."""
        return asdict(self)

    def summary(self) -> str:
        """Return a compact one-line summary."""
        return (
            f"{self.model_key} [{self.split}] @thr={self.threshold:.4f}: "
            f"P={self.precision:.4f} R={self.recall:.4f} F1={self.f1:.4f} "
            f"PR-AUC={self.pr_auc:.4f} | TP={self.true_positives} FP={self.false_positives} "
            f"FN={self.false_negatives}"
        )


def _validate_inputs(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coerce and validate a label/probability pair.

    Args:
        y_true: Binary ground truth.
        y_proba: Positive-class probabilities.

    Returns:
        ``(y_true, y_proba)`` as 1-D arrays.

    Raises:
        ValueError: On length mismatch, non-binary labels, probabilities outside
            [0, 1], non-finite values, or a single-class ground truth.
    """
    truth = np.asarray(y_true).ravel()
    proba = np.asarray(y_proba, dtype=np.float64).ravel()

    if truth.shape != proba.shape:
        raise ValueError(f"Shape mismatch: y_true {truth.shape} vs y_proba {proba.shape}.")
    if truth.size == 0:
        raise ValueError("Empty input arrays.")
    if not np.isfinite(proba).all():
        raise ValueError("y_proba contains NaN or infinite values.")
    if proba.min() < 0.0 or proba.max() > 1.0:
        raise ValueError(f"y_proba must lie in [0, 1]; got [{proba.min()}, {proba.max()}].")

    observed = set(np.unique(truth).tolist())
    if not observed.issubset({0, 1}):
        raise ValueError(f"y_true must be binary 0/1; observed {sorted(observed)}.")
    if len(observed) < 2:
        raise ValueError("y_true contains a single class; precision/recall are undefined.")
    return truth, proba


def expected_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    amounts: np.ndarray | None = None,
    config: CostConfig | None = None,
) -> float:
    """Compute the business cost of a set of decisions.

    Args:
        y_true: Binary ground truth.
        y_pred: Binary predictions.
        amounts: Transaction amounts aligned to ``y_true``. Required when the
            cost model charges missed fraud at transaction value.
        config: Cost model.

    Returns:
        Total cost in currency units.

    Raises:
        ValueError: If amounts are needed but missing, or lengths disagree.
    """
    cfg = config or CostConfig()
    truth = np.asarray(y_true).ravel()
    pred = np.asarray(y_pred).ravel()
    if truth.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true {truth.shape} vs y_pred {pred.shape}.")

    false_positive = (pred == 1) & (truth == 0)
    false_negative = (pred == 0) & (truth == 1)
    cost = float(false_positive.sum()) * cfg.cost_per_false_positive

    if cfg.false_negative_cost_is_amount:
        if amounts is None:
            raise ValueError(
                "Cost model charges missed fraud at transaction value, but no amounts "
                "were supplied. Pass amounts= or set false_negative_cost_is_amount=False."
            )
        values = np.asarray(amounts, dtype=np.float64).ravel()
        if values.shape != truth.shape:
            raise ValueError(f"amounts has shape {values.shape}, expected {truth.shape}.")
        cost += float(values[false_negative].sum())
    else:
        cost += float(false_negative.sum()) * cfg.cost_per_false_negative
    return cost


def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    model_key: str = "model",
    split: str = "test",
    amounts: np.ndarray | None = None,
    cost_config: CostConfig | None = None,
) -> ClassificationMetrics:
    """Score a probability vector at a fixed threshold.

    Args:
        y_true: Binary ground truth.
        y_proba: Positive-class probabilities.
        threshold: Decision threshold; a row is flagged when ``proba >= threshold``.
        model_key: Label carried into the result.
        split: Label carried into the result.
        amounts: Transaction amounts, for cost and value-recall metrics.
        cost_config: Business cost model.

    Returns:
        A populated :class:`ClassificationMetrics`.

    Raises:
        ValueError: If the threshold is outside [0, 1] or the inputs are invalid.
    """
    truth, proba = _validate_inputs(y_true, y_proba)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}.")

    predictions = (proba >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()

    if amounts is not None:
        values = np.asarray(amounts, dtype=np.float64).ravel()
        fraud_value = values[truth == 1].sum()
        caught_value = values[(truth == 1) & (predictions == 1)].sum()
        amount_recall = float(caught_value / fraud_value) if fraud_value > 0 else 0.0
        cost = expected_cost(truth, predictions, values, cost_config)
    else:
        amount_recall = float("nan")
        cfg = cost_config or CostConfig()
        flat = CostConfig(
            cost_per_false_positive=cfg.cost_per_false_positive,
            false_negative_cost_is_amount=False,
            cost_per_false_negative=cfg.cost_per_false_negative,
        )
        cost = expected_cost(truth, predictions, None, flat)

    return ClassificationMetrics(
        model_key=model_key,
        split=split,
        threshold=float(threshold),
        precision=float(precision_score(truth, predictions, zero_division=0)),
        recall=float(recall_score(truth, predictions, zero_division=0)),
        f1=float(f1_score(truth, predictions, zero_division=0)),
        pr_auc=float(average_precision_score(truth, proba)),
        roc_auc=float(roc_auc_score(truth, proba)),
        mcc=float(matthews_corrcoef(truth, predictions)),
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
        n_alerts=int(predictions.sum()),
        alert_rate=float(predictions.mean()),
        expected_cost=float(cost),
        amount_recall=amount_recall,
        n_samples=int(truth.size),
    )


def select_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    config: ThresholdConfig | None = None,
    amounts: np.ndarray | None = None,
    cost_config: CostConfig | None = None,
) -> float:
    """Choose a decision threshold on out-of-fold predictions.

    ``"f1"``
        Maximises F1 over every distinct probability cut produced by
        :func:`~sklearn.metrics.precision_recall_curve`. Exhaustive and exact,
        because the curve's thresholds are precisely the points where the
        confusion matrix changes.
    ``"cost"``
        Minimises expected business cost over a 300-point grid of candidate
        cuts drawn from the same curve.
    ``"fixed"``
        Returns the configured constant.

    Args:
        y_true: Binary ground truth (out-of-fold training labels).
        y_proba: Out-of-fold positive-class probabilities.
        config: Threshold policy.
        amounts: Transaction amounts, required for the cost objective.
        cost_config: Business cost model.

    Returns:
        The selected threshold.

    Raises:
        ValueError: If the objective is unknown or required amounts are missing.
    """
    cfg = config or ThresholdConfig()
    truth, proba = _validate_inputs(y_true, y_proba)

    if cfg.objective == "fixed":
        return float(cfg.fixed_value)

    precision, recall, thresholds = precision_recall_curve(truth, proba)
    # precision_recall_curve returns one more precision/recall point than
    # thresholds (the terminal (1, 0) point), so drop the last entry.
    precision, recall = precision[:-1], recall[:-1]

    if cfg.objective == "f1":
        denominator = precision + recall
        f1_scores = np.divide(
            2 * precision * recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        best = int(np.argmax(f1_scores))
        chosen = float(thresholds[best])
        logger.info(
            "Threshold[f1]=%.4f (OOF F1=%.4f, P=%.4f, R=%.4f)",
            chosen,
            f1_scores[best],
            precision[best],
            recall[best],
        )
        return chosen

    if cfg.objective == "cost":
        if amounts is None and (cost_config or CostConfig()).false_negative_cost_is_amount:
            raise ValueError("Cost-based threshold selection requires transaction amounts.")
        grid = np.quantile(thresholds, np.linspace(0.0, 1.0, num=min(300, thresholds.size)))
        costs = [
            expected_cost(truth, (proba >= candidate).astype(np.int8), amounts, cost_config)
            for candidate in grid
        ]
        best = int(np.argmin(costs))
        chosen = float(grid[best])
        logger.info("Threshold[cost]=%.4f (expected cost %.2f)", chosen, costs[best])
        return chosen

    raise ValueError(f"Unknown threshold objective: {cfg.objective!r}")


def relative_lift(champion_value: float, baseline_value: float) -> float:
    """Relative improvement of a champion over a baseline, as a percentage.

    Args:
        champion_value: Champion metric value.
        baseline_value: Baseline metric value.

    Returns:
        ``100 * (champion - baseline) / baseline``. Returns ``nan`` when the
        baseline is zero, rather than reporting an infinite improvement.
    """
    if baseline_value == 0:
        return float("nan")
    return 100.0 * (champion_value - baseline_value) / abs(baseline_value)


def paired_bootstrap_lift(
    y_true: np.ndarray,
    champion_proba: np.ndarray,
    baseline_proba: np.ndarray,
    champion_threshold: float,
    baseline_threshold: float,
    metric: MetricName = "f1",
    n_bootstrap: int = 500,
    random_state: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap a confidence interval for the champion-over-baseline lift.

    Both models are resampled on the **same** bootstrap indices, so the
    comparison is paired and the interval reflects the uncertainty in the
    *difference* rather than the sum of two independent uncertainties. With only
    ~98 positives in a test partition, a point estimate on its own is not
    evidence; this is what turns "XGBoost scored higher" into "XGBoost scores
    higher than the baseline in X % of resamples".

    Args:
        y_true: Binary ground truth.
        champion_proba: Champion probabilities.
        baseline_proba: Baseline probabilities.
        champion_threshold: Frozen champion threshold.
        baseline_threshold: Frozen baseline threshold.
        metric: Metric to compare.
        n_bootstrap: Resample count.
        random_state: Seed.
        alpha: Two-sided interval width (0.05 -> 95 % interval).

    Returns:
        Dictionary with the point estimate, interval bounds, and the fraction of
        resamples in which the champion won.

    Raises:
        ValueError: If the metric name is unknown.
    """
    truth, champ = _validate_inputs(y_true, champion_proba)
    _, base = _validate_inputs(y_true, baseline_proba)

    def _score(indices: np.ndarray, proba: np.ndarray, threshold: float) -> float:
        subset_truth = truth[indices]
        subset_proba = proba[indices]
        predictions = (subset_proba >= threshold).astype(np.int8)
        if metric == "precision":
            return float(precision_score(subset_truth, predictions, zero_division=0))
        if metric == "recall":
            return float(recall_score(subset_truth, predictions, zero_division=0))
        if metric == "f1":
            return float(f1_score(subset_truth, predictions, zero_division=0))
        if metric == "pr_auc":
            return float(average_precision_score(subset_truth, subset_proba))
        if metric == "roc_auc":
            return float(roc_auc_score(subset_truth, subset_proba))
        if metric == "mcc":
            return float(matthews_corrcoef(subset_truth, predictions))
        raise ValueError(f"Unknown metric: {metric!r}")

    all_idx = np.arange(truth.size)
    point = relative_lift(
        _score(all_idx, champ, champion_threshold),
        _score(all_idx, base, baseline_threshold),
    )

    rng = np.random.default_rng(random_state)
    positives = np.flatnonzero(truth == 1)
    negatives = np.flatnonzero(truth == 0)
    lifts: list[float] = []
    wins = 0
    for _ in range(n_bootstrap):
        # Stratified bootstrap: resample each class to its original size, so no
        # replicate can accidentally contain zero positives.
        indices = np.concatenate(
            [
                rng.choice(positives, size=positives.size, replace=True),
                rng.choice(negatives, size=negatives.size, replace=True),
            ]
        )
        champion_score = _score(indices, champ, champion_threshold)
        baseline_score = _score(indices, base, baseline_threshold)
        lifts.append(relative_lift(champion_score, baseline_score))
        wins += int(champion_score > baseline_score)

    finite = np.asarray([value for value in lifts if np.isfinite(value)], dtype=np.float64)
    return {
        "metric": metric,  # type: ignore[dict-item]
        "lift_pct": point,
        "ci_low": float(np.quantile(finite, alpha / 2)) if finite.size else float("nan"),
        "ci_high": float(np.quantile(finite, 1 - alpha / 2)) if finite.size else float("nan"),
        "win_rate": wins / n_bootstrap,
        "n_bootstrap": float(n_bootstrap),
    }


__all__ = [
    "ClassificationMetrics",
    "MetricName",
    "compute_metrics",
    "expected_cost",
    "paired_bootstrap_lift",
    "relative_lift",
    "select_threshold",
]
