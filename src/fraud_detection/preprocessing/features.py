"""Phase 2a - Feature engineering and scaling.

Everything in this module is either **stateless** (pure row-wise arithmetic) or
**fitted inside a scikit-learn pipeline**. That is not a stylistic preference,
it is the leakage contract: a transformation that learns a parameter from data
must learn it from the training fold only, and the only reliable way to enforce
that across five cross-validation folds is to let the pipeline own it.

What is engineered and why
--------------------------
``Amount`` -> ``Amount_log``
    Transaction amounts are right-skewed with skewness ~17 and a maximum of
    25,691 against a median of 22. Under a linear model the raw column lets a
    handful of large transactions dominate the loss gradient; under a
    distance-based step it dominates the metric outright. ``log1p`` compresses
    the tail to near-normality while remaining defined at zero.

``Time`` -> ``Hour_sin`` / ``Hour_cos``
    ``Time`` is *seconds since the first record*, so it is a monotone proxy for
    row position. Feeding it in raw invites the model to memorise "fraud happens
    around second 40,000" - which is an artefact of this particular two-day
    export and cannot generalise, and which becomes actively harmful under a
    temporal split where test values lie entirely outside the training range.
    The signal that *does* generalise is time of day: fraud concentrates in the
    small hours when legitimate volume collapses. Projecting the hour onto a
    unit circle encodes that cyclically, so 23:00 and 01:00 sit close together
    instead of at opposite ends of a line.

``V1``..``V28``
    Left as published. They are already principal components; the pipeline only
    standardises them (see below).

Why standardise components that are already PCA output?
-------------------------------------------------------
The published components are orthogonal and centred but retain their eigenvalue
scaling, so ``V1`` carries far more variance than ``V28``. Every distance-based
step downstream - Isolation Forest, Elliptic Envelope, t-SNE - and every
regularised linear model treats a unit of ``V1`` as equal to a unit of ``V28``.
Without standardisation the L2 penalty in logistic regression silently
over-penalises the low-variance components, and the neighbour graph in t-SNE is
effectively computed on the top three components alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

from fraud_detection.logging_utils import get_logger

logger = get_logger(__name__)

SECONDS_PER_DAY: int = 86_400
SECONDS_PER_HOUR: int = 3_600


def engineer_features(
    features: pd.DataFrame,
    time_column: str = "Time",
    amount_column: str = "Amount",
) -> pd.DataFrame:
    """Apply the stateless feature transformations.

    Pure function of its input row-by-row: no fitted parameters, therefore no
    possible train/test leakage, therefore safe to apply before splitting.

    Args:
        features: Design matrix containing at least the time and amount columns.
        time_column: Name of the elapsed-seconds column.
        amount_column: Name of the transaction amount column.

    Returns:
        A new dataframe with ``Amount_log``, ``Hour_sin`` and ``Hour_cos``
        replacing the raw amount and time columns. Columns that are absent are
        skipped, so the function is idempotent.

    Raises:
        TypeError: If ``features`` is not a :class:`pandas.DataFrame`.
        ValueError: If the amount column contains negative values, which would
            make ``log1p`` undefined.
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame, got {type(features).__name__}.")

    out = features.copy()

    if amount_column in out.columns:
        amounts = out[amount_column].to_numpy(dtype=np.float64)
        if np.any(amounts < 0):
            raise ValueError(
                f"Column '{amount_column}' contains negative values; log1p is undefined. "
                "Refunds/chargebacks must be handled explicitly before this step."
            )
        out["Amount_log"] = np.log1p(amounts)
        out = out.drop(columns=[amount_column])

    if time_column in out.columns:
        seconds_into_day = out[time_column].to_numpy(dtype=np.float64) % SECONDS_PER_DAY
        angle = 2.0 * np.pi * seconds_into_day / SECONDS_PER_DAY
        out["Hour_sin"] = np.sin(angle)
        out["Hour_cos"] = np.cos(angle)
        out = out.drop(columns=[time_column])

    return out


def engineered_feature_names(
    features: pd.DataFrame,
    time_column: str = "Time",
    amount_column: str = "Amount",
) -> list[str]:
    """Return the column names produced by :func:`engineer_features`.

    Args:
        features: A representative design matrix.
        time_column: Name of the elapsed-seconds column.
        amount_column: Name of the transaction amount column.

    Returns:
        Ordered list of engineered column names.
    """
    return list(engineer_features(features.head(1), time_column, amount_column).columns)


def _heavy_tailed_columns(frame: pd.DataFrame) -> list[str]:
    """Select columns scaled by median/IQR rather than mean/std."""
    return [column for column in frame.columns if column.startswith("Amount")]


def _gaussian_columns(frame: pd.DataFrame) -> list[str]:
    """Select columns scaled by mean/std."""
    return [column for column in frame.columns if not column.startswith("Amount")]


def build_preprocessor(engineer: bool = True) -> Pipeline:
    """Build the fitted-on-train-only preprocessing pipeline.

    Structure::

        engineer (stateless) -> ColumnTransformer
                                    |- RobustScaler   on Amount_log
                                    |- StandardScaler on V1..V28, Hour_sin/cos

    ``RobustScaler`` centres on the median and scales by the interquartile
    range, so the residual tail of the log-amount distribution cannot drag the
    location and scale estimates the way a mean and standard deviation would.
    The component columns are near-Gaussian by construction and take the
    standard mean/variance treatment.

    Args:
        engineer: Include the stateless engineering step. Set ``False`` when the
            caller has already engineered the frame.

    Returns:
        An unfitted :class:`~sklearn.pipeline.Pipeline` emitting a dense array.
    """
    scaler = ColumnTransformer(
        transformers=[
            ("robust", RobustScaler(), _heavy_tailed_columns),
            ("standard", StandardScaler(), _gaussian_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps: list[tuple[str, object]] = []
    if engineer:
        steps.append(
            (
                "engineer",
                FunctionTransformer(engineer_features, validate=False, feature_names_out=None),
            )
        )
    steps.append(("scale", scaler))
    return Pipeline(steps)


__all__ = [
    "SECONDS_PER_DAY",
    "SECONDS_PER_HOUR",
    "build_preprocessor",
    "engineer_features",
    "engineered_feature_names",
]
