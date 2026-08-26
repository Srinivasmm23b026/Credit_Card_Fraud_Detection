"""Phase 4b - Cross-validation and training under class imbalance.

Why ``StratifiedKFold`` is not optional here
============================================
With 492 positives in 284k rows, a plain ``KFold`` gives every fold a fraud
count drawn from a Binomial with a mean of ~98 and a standard deviation of ~10.
Folds routinely differ by 30 % in positive count, which alone moves fold
precision by several points and turns the fold-to-fold spread into noise about
the *split* rather than about the *model*. Stratification fixes the positive
count per fold by construction, so the reported standard deviation measures what
it claims to measure.

The per-fold protocol, in order
-------------------------------
1. Split the training partition into a fit-fold and a validation fold,
   stratified on the target.
2. **Fit the outlier filter on the fit-fold's majority class only**, and drop
   the flagged rows from the fit-fold. The validation fold is never filtered:
   removing hard rows from an evaluation set is scoring your own exam.
3. Fit ``engineer -> scale -> [reduce] -> classifier`` on the surviving rows.
   Every fitted parameter comes from the fit-fold alone.
4. Score the untouched validation fold and store the probabilities.

Concatenating step 4 across folds yields an **out-of-fold (OOF) probability for
every training row**, each produced by a model that never saw that row. Those
OOF probabilities are what the decision threshold is tuned on, which keeps the
test partition genuinely untouched until the final scoring call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from fraud_detection.config import ExperimentConfig
from fraud_detection.evaluation.metrics import (
    ClassificationMetrics,
    compute_metrics,
    select_threshold,
)
from fraud_detection.logging_utils import get_logger, timed
from fraud_detection.models.zoo import MODEL_REGISTRY, build_model_pipeline
from fraud_detection.preprocessing.outliers import MajorityClassOutlierFilter

logger = get_logger(__name__)


@dataclass
class CVResult:
    """Cross-validation outcome for one model.

    Attributes:
        model_key: Registry key.
        oof_proba: Out-of-fold positive-class probability for every training row.
        fold_pr_auc: Per-fold average precision on the held-out fold.
        fold_fit_seconds: Per-fold wall-clock fit time.
        n_outliers_removed: Per-fold count of discarded majority rows.
        scale_pos_weight: Per-fold negative/positive ratio actually used.
    """

    model_key: str
    oof_proba: np.ndarray
    fold_pr_auc: list[float] = field(default_factory=list)
    fold_fit_seconds: list[float] = field(default_factory=list)
    n_outliers_removed: list[int] = field(default_factory=list)
    scale_pos_weight: list[float] = field(default_factory=list)

    @property
    def mean_pr_auc(self) -> float:
        """Mean out-of-fold PR-AUC across folds."""
        return float(np.mean(self.fold_pr_auc)) if self.fold_pr_auc else float("nan")

    @property
    def std_pr_auc(self) -> float:
        """Standard deviation of PR-AUC across folds."""
        return float(np.std(self.fold_pr_auc, ddof=1)) if len(self.fold_pr_auc) > 1 else 0.0

    @property
    def total_fit_seconds(self) -> float:
        """Total time spent fitting across all folds."""
        return float(np.sum(self.fold_fit_seconds))

    def summary(self) -> str:
        """Return a compact one-line summary."""
        return (
            f"{self.model_key}: CV PR-AUC {self.mean_pr_auc:.4f} +/- {self.std_pr_auc:.4f} "
            f"across {len(self.fold_pr_auc)} folds ({self.total_fit_seconds:.1f}s total fit)"
        )


@dataclass
class TrainedModel:
    """A fitted model together with everything needed to judge it.

    Attributes:
        model_key: Registry key.
        display_name: Human-readable name.
        role: ``"baseline"`` or ``"champion"``.
        pipeline: The pipeline refitted on the full (filtered) training partition.
        threshold: Decision threshold frozen from out-of-fold predictions.
        cv: The cross-validation result.
        oof_metrics: Metrics on out-of-fold training predictions.
        test_metrics: Metrics on the held-out test partition.
        test_proba: Test-set probabilities, retained for curve plotting and the
            paired bootstrap.
        final_fit_seconds: Time to fit the final model.
    """

    model_key: str
    display_name: str
    role: str
    pipeline: Pipeline
    threshold: float
    cv: CVResult
    oof_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    test_proba: np.ndarray
    final_fit_seconds: float


def _scale_pos_weight(target: pd.Series | np.ndarray) -> float:
    """Return the negative/positive ratio of a target vector.

    Args:
        target: Binary target.

    Returns:
        ``n_negative / n_positive``, or ``1.0`` if there are no positives.
    """
    values = np.asarray(target).ravel()
    n_positive = int((values == 1).sum())
    n_negative = int((values == 0).sum())
    return float(n_negative / n_positive) if n_positive else 1.0


def cross_validate_model(
    model_key: str,
    features: pd.DataFrame,
    target: pd.Series,
    config: ExperimentConfig | None = None,
) -> CVResult:
    """Run stratified cross-validation and collect out-of-fold probabilities.

    Args:
        model_key: Registry key.
        features: Training design matrix (raw columns; engineering happens
            inside the pipeline).
        target: Binary training target.
        config: Experiment configuration.

    Returns:
        A populated :class:`CVResult`.

    Raises:
        KeyError: If the model key is unknown.
        ValueError: If any fold would contain no positive examples.
    """
    cfg = config or ExperimentConfig()
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {model_key!r}. Available: {sorted(MODEL_REGISTRY)}")

    n_positives = int((target == 1).sum())
    if n_positives < cfg.cv.n_splits:
        raise ValueError(
            f"Only {n_positives} positives for {cfg.cv.n_splits} folds; "
            "every fold needs at least one."
        )

    splitter = StratifiedKFold(
        n_splits=cfg.cv.n_splits,
        shuffle=cfg.cv.shuffle,
        random_state=cfg.cv.random_state if cfg.cv.shuffle else None,
    )
    result = CVResult(model_key=model_key, oof_proba=np.zeros(len(target), dtype=np.float64))

    for fold, (fit_idx, val_idx) in enumerate(splitter.split(features, target), start=1):
        x_fit, y_fit = features.iloc[fit_idx], target.iloc[fit_idx]
        x_val, y_val = features.iloc[val_idx], target.iloc[val_idx]

        # (2) Outlier suppression, fitted and applied to the fit-fold only.
        n_before = len(x_fit)
        if cfg.outliers.enabled and cfg.outliers.method != "none":
            outlier_filter = MajorityClassOutlierFilter(cfg.outliers)
            x_fit, y_fit = outlier_filter.fit_resample(x_fit, y_fit)
        n_removed = n_before - len(x_fit)

        # (3) Fit the full chain on the surviving rows.
        weight = _scale_pos_weight(y_fit)
        pipeline = build_model_pipeline(
            model_key,
            reduction=cfg.reduction,
            scale_pos_weight=weight,
            random_state=cfg.random_state,
        )
        start = time.perf_counter()
        pipeline.fit(x_fit, y_fit)
        elapsed = time.perf_counter() - start

        # (4) Score the untouched validation fold.
        fold_proba = pipeline.predict_proba(x_val)[:, 1]
        result.oof_proba[val_idx] = fold_proba

        fold_metrics = compute_metrics(
            y_val.to_numpy(), fold_proba, threshold=0.5, model_key=model_key, split=f"fold{fold}"
        )
        result.fold_pr_auc.append(fold_metrics.pr_auc)
        result.fold_fit_seconds.append(elapsed)
        result.n_outliers_removed.append(n_removed)
        result.scale_pos_weight.append(weight)

        logger.info(
            "  fold %d/%d | PR-AUC %.4f | %d rows dropped as outliers | %.1fs",
            fold,
            cfg.cv.n_splits,
            fold_metrics.pr_auc,
            n_removed,
            elapsed,
        )

    logger.info(result.summary())
    return result


def fit_final_model(
    model_key: str,
    features: pd.DataFrame,
    target: pd.Series,
    config: ExperimentConfig | None = None,
) -> tuple[Pipeline, float]:
    """Refit the pipeline on the full training partition.

    The outlier filter is refitted here on the whole training partition - the
    same rule as inside a fold, applied to the union of all fit-folds.

    Args:
        model_key: Registry key.
        features: Full training design matrix.
        target: Full training target.
        config: Experiment configuration.

    Returns:
        Tuple of the fitted pipeline and the fit duration in seconds.
    """
    cfg = config or ExperimentConfig()

    x_fit, y_fit = features, target
    if cfg.outliers.enabled and cfg.outliers.method != "none":
        x_fit, y_fit = MajorityClassOutlierFilter(cfg.outliers).fit_resample(features, target)

    pipeline = build_model_pipeline(
        model_key,
        reduction=cfg.reduction,
        scale_pos_weight=_scale_pos_weight(y_fit),
        random_state=cfg.random_state,
    )
    start = time.perf_counter()
    pipeline.fit(x_fit, y_fit)
    elapsed = time.perf_counter() - start
    logger.info("Final %s fitted on %d rows in %.1fs", model_key, len(x_fit), elapsed)
    return pipeline, elapsed


def train_model(
    model_key: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    config: ExperimentConfig | None = None,
    train_amounts: np.ndarray | None = None,
    test_amounts: np.ndarray | None = None,
) -> TrainedModel:
    """Cross-validate, freeze a threshold, refit, and score the test partition.

    Args:
        model_key: Registry key.
        x_train: Training design matrix.
        y_train: Training target.
        x_test: Held-out test design matrix.
        y_test: Held-out test target.
        config: Experiment configuration.
        train_amounts: Training transaction amounts, for cost-based threshold
            selection.
        test_amounts: Test transaction amounts, for cost and value-recall metrics.

    Returns:
        A fully populated :class:`TrainedModel`.
    """
    cfg = config or ExperimentConfig()
    spec = MODEL_REGISTRY[model_key]

    with timed(f"Cross-validating {spec.display_name}", logger):
        cv_result = cross_validate_model(model_key, x_train, y_train, cfg)

    # The threshold is chosen here, on out-of-fold training predictions, and is
    # not revisited after the test set is scored.
    threshold = select_threshold(
        y_train.to_numpy(),
        cv_result.oof_proba,
        cfg.threshold,
        amounts=train_amounts,
        cost_config=cfg.cost,
    )
    oof_metrics = compute_metrics(
        y_train.to_numpy(),
        cv_result.oof_proba,
        threshold=threshold,
        model_key=model_key,
        split="oof",
        amounts=train_amounts,
        cost_config=cfg.cost,
    )

    with timed(f"Refitting {spec.display_name} on the full training partition", logger):
        pipeline, fit_seconds = fit_final_model(model_key, x_train, y_train, cfg)

    test_proba = pipeline.predict_proba(x_test)[:, 1]
    test_metrics = compute_metrics(
        y_test.to_numpy(),
        test_proba,
        threshold=threshold,
        model_key=model_key,
        split="test",
        amounts=test_amounts,
        cost_config=cfg.cost,
    )
    logger.info(test_metrics.summary())

    return TrainedModel(
        model_key=model_key,
        display_name=spec.display_name,
        role=spec.role,
        pipeline=pipeline,
        threshold=threshold,
        cv=cv_result,
        oof_metrics=oof_metrics,
        test_metrics=test_metrics,
        test_proba=test_proba,
        final_fit_seconds=fit_seconds,
    )


def extract_feature_importance(model: TrainedModel, top_n: int = 15) -> pd.DataFrame | None:
    """Return the model's feature importances when it exposes any.

    Args:
        model: A trained model.
        top_n: Number of rows to return.

    Returns:
        A dataframe of ``feature``/``importance`` sorted descending, or ``None``
        for estimators that expose neither ``feature_importances_`` nor
        ``coef_``.
    """
    estimator: Any = model.pipeline.named_steps["clf"]
    try:
        names = list(model.pipeline[:-1].get_feature_names_out())
    except (AttributeError, ValueError):  # pragma: no cover - depends on step mix
        names = None

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=np.float64)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=np.float64).ravel())
    else:
        return None

    if names is None or len(names) != len(values):
        names = [f"component_{i}" for i in range(len(values))]

    frame = pd.DataFrame({"feature": names, "importance": values})
    return frame.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


__all__ = [
    "CVResult",
    "TrainedModel",
    "cross_validate_model",
    "extract_feature_importance",
    "fit_final_model",
    "train_model",
]
