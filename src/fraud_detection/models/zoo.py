"""Phase 4a - The model zoo.

Three estimators spanning the decision-boundary spectrum, each configured for a
1:577 imbalance rather than left at library defaults.

Logistic Regression - the linear baseline
-----------------------------------------
A single hyperplane in the (reduced) feature space. It is the right first model
because it is fast, calibrated-ish, and every coefficient is auditable - which
matters when a declined transaction has to be justified to a regulator. Its
ceiling is exactly its assumption: fraud must be linearly separable from
legitimate activity after the fixed feature map. ``class_weight="balanced"``
re-weights the log-loss by :math:`n / (2 n_c)`, so the 492 positives carry the
same total gradient mass as the 284,315 negatives. Without it the optimiser's
best move is to predict "legitimate" everywhere.

Random Forest - the bagged non-linear baseline
----------------------------------------------
Many deep, decorrelated trees averaged together. Variance reduction through
independence: each tree overfits differently, and the mean cancels most of it.
It captures interactions the linear model cannot, but every tree is fitted on
the *same* target, so no tree is aware of what the others got wrong.
``class_weight="balanced_subsample"`` re-weights within each bootstrap draw,
which matters because a bootstrap sample of 228k rows can easily contain only a
few dozen frauds.

XGBoost - the champion
----------------------
Gradient boosting: trees fitted **sequentially on the gradient of the loss**, so
each new tree is a correction term aimed at the residual error of the current
ensemble. See :mod:`fraud_detection.evaluation.benchmark` for why that objective
is worth a double-digit relative lift on this problem. ``scale_pos_weight`` is
set to the training-fold negative/positive ratio, which multiplies the gradient
and Hessian contributions of positive examples so the split-gain criterion can
actually see them.

Fair-comparison protocol
------------------------
All three models receive **identical inputs**: the same engineered features, the
same scaler, the same optional reduction, the same folds, the same outlier
filter. Hyperparameters are set to reasonable, conventional values for each
family - no baseline is handicapped to flatter the champion. Where reduction
helps one family and hurts another, the ablation reports it rather than quietly
picking the favourable setting per model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from fraud_detection.config import ReductionConfig
from fraud_detection.dimensionality.reduction import build_reducer
from fraud_detection.logging_utils import get_logger
from fraud_detection.preprocessing.features import build_preprocessor

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and factory for one estimator.

    Attributes:
        key: Registry key used throughout the pipeline and artefact filenames.
        display_name: Human-readable name for tables and figures.
        family: ``"linear"``, ``"bagging"`` or ``"boosting"``.
        role: ``"baseline"`` or ``"champion"``.
        factory: Callable ``(scale_pos_weight, random_state) -> estimator``.
        one_liner: Short description used in the generated report.
    """

    key: str
    display_name: str
    family: str
    role: str
    factory: Callable[[float, int], BaseEstimator]
    one_liner: str


def _logistic_regression(scale_pos_weight: float, random_state: int) -> LogisticRegression:
    """Build the linear baseline.

    Args:
        scale_pos_weight: Unused; ``class_weight="balanced"`` derives its own
            weights from the training fold. Accepted for factory uniformity.
        random_state: Seed.

    Returns:
        A configured :class:`~sklearn.linear_model.LogisticRegression`.
    """
    del scale_pos_weight
    # `penalty` and `n_jobs` are deliberately left unset: L2 is the default
    # regularisation across supported scikit-learn versions, and both arguments
    # are deprecated from 1.8 onward. C=0.1 is the ridge strength that matters.
    return LogisticRegression(
        C=0.1,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2_000,
        tol=1e-4,
        random_state=random_state,
    )


def _random_forest(scale_pos_weight: float, random_state: int) -> RandomForestClassifier:
    """Build the bagged non-linear baseline.

    Args:
        scale_pos_weight: Unused; handled by ``class_weight``.
        random_state: Seed.

    Returns:
        A configured :class:`~sklearn.ensemble.RandomForestClassifier`.
    """
    del scale_pos_weight
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        bootstrap=True,
        random_state=random_state,
        n_jobs=-1,
    )


def _xgboost(scale_pos_weight: float, random_state: int) -> XGBClassifier:
    """Build the gradient-boosted champion.

    Args:
        scale_pos_weight: Negative/positive ratio of the training fold.
        random_state: Seed.

    Returns:
        A configured :class:`~xgboost.XGBClassifier`.
    """
    return XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.0,
        reg_lambda=1.0,
        reg_alpha=0.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        key="logistic_regression",
        display_name="Logistic Regression",
        family="linear",
        role="baseline",
        factory=_logistic_regression,
        one_liner="One hyperplane; class-balanced log-loss; fully auditable coefficients.",
    ),
    "random_forest": ModelSpec(
        key="random_forest",
        display_name="Random Forest",
        family="bagging",
        role="baseline",
        factory=_random_forest,
        one_liner="300 decorrelated trees averaged; variance reduction, no error feedback.",
    ),
    "xgboost": ModelSpec(
        key="xgboost",
        display_name="XGBoost",
        family="boosting",
        role="champion",
        factory=_xgboost,
        one_liner="600 sequential trees on the loss gradient; second-order split gains.",
    ),
}


def build_estimator(
    model_key: str,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> BaseEstimator:
    """Instantiate a bare estimator from the registry.

    Args:
        model_key: Registry key.
        scale_pos_weight: Negative/positive ratio for the training fold.
        random_state: Seed.

    Returns:
        An unfitted estimator.

    Raises:
        KeyError: If the key is not registered.
        ValueError: If ``scale_pos_weight`` is not positive.
    """
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {model_key!r}. Available: {sorted(MODEL_REGISTRY)}")
    if scale_pos_weight <= 0:
        raise ValueError(f"scale_pos_weight must be positive, got {scale_pos_weight}.")
    return MODEL_REGISTRY[model_key].factory(scale_pos_weight, random_state)


def build_model_pipeline(
    model_key: str,
    reduction: ReductionConfig | None = None,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Assemble the full deployable pipeline for one model.

    Structure::

        engineer -> scale -> [reduce] -> classifier

    Every fitted parameter in the chain - the scaler statistics, the PCA basis,
    the model itself - is learned inside :meth:`fit`, so calling ``fit`` on a
    training fold and ``predict_proba`` on a validation fold is leakage-free by
    construction.

    Args:
        model_key: Registry key.
        reduction: Reduction settings; ``None`` or ``method="none"`` skips it.
        scale_pos_weight: Negative/positive ratio for the training fold.
        random_state: Seed.

    Returns:
        An unfitted :class:`~sklearn.pipeline.Pipeline`.
    """
    steps: list[tuple[str, Any]] = [("preprocess", build_preprocessor(engineer=True))]

    reducer = build_reducer(reduction) if reduction is not None else None
    if reducer is not None:
        steps.append(("reduce", reducer))

    steps.append(("clf", build_estimator(model_key, scale_pos_weight, random_state)))
    return Pipeline(steps)


def describe_models() -> list[dict[str, str]]:
    """Return the registry as rows for a summary table.

    Returns:
        One dictionary per registered model.
    """
    return [
        {
            "key": spec.key,
            "model": spec.display_name,
            "family": spec.family,
            "role": spec.role,
            "summary": spec.one_liner,
        }
        for spec in MODEL_REGISTRY.values()
    ]


__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "build_estimator",
    "build_model_pipeline",
    "describe_models",
]
