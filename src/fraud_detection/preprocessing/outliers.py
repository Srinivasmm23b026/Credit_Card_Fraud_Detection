r"""Phase 2b - Outlier detection before dimensionality reduction.

The mathematical rationale
==========================

**1. PCA is an L2 optimisation, so its solution is unbounded in the tails.**

PCA chooses the projection that minimises squared reconstruction error, i.e. it
solves

.. math::
    \max_{\|w\|=1} w^\top \Sigma w, \qquad
    \Sigma = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})(x_i - \bar{x})^\top

Each observation contributes to :math:`\Sigma` through an *outer product*, so
its influence grows with the **square** of its deviation. A point ten standard
deviations from the centroid contributes a hundred times the covariance mass of
a one-sigma point. With :math:`n \approx 228{,}000` training rows, a few hundred
such points are enough to rotate the leading eigenvector measurably. The
resulting basis is then optimised to explain *the outliers'* variance rather
than the structure shared by the bulk of the data - the "skewed manifold"
failure. The same square-of-deviation sensitivity applies to Truncated SVD,
which optimises the same Frobenius-norm objective without the centring step.

**2. The influence is asymmetric under class imbalance.**

Let :math:`\pi = 0.0017` be the fraud rate. The covariance decomposes as

.. math::
    \Sigma = (1-\pi)\Sigma_0 + \pi\Sigma_1 + \pi(1-\pi)(\mu_1-\mu_0)(\mu_1-\mu_0)^\top

The discriminative term - the between-class scatter that actually separates
fraud from non-fraud - is weighted by :math:`\pi(1-\pi) \approx 0.0017`. The
majority class's internal scatter is weighted by :math:`0.998`. Unsupervised
variance maximisation is therefore governed almost entirely by the shape of the
legitimate-transaction cloud, and a handful of extreme legitimate records can
move the basis further than *the entire fraud class combined*. Cleaning the
majority cloud is not cosmetic tidying; it is the only lever that meaningfully
improves the conditioning of the projection.

**3. Which is exactly why the detector must never see the minority class.**

Fraud *is* anomaly. Any unsupervised outlier detector fitted on the pooled data
assigns fraudulent transactions high anomaly scores by construction - that is
its job - and filtering on those scores deletes the positive class you are
being paid to find. With 492 positives, discarding even 15 % of them costs ~74
examples and is unrecoverable: no amount of downstream boosting reconstructs a
signal that was removed from the training set.

The rule this module enforces:

* Fit the detector on **majority-class training rows only**.
* Apply the mask to **majority-class training rows only**; every fraud row
  survives unconditionally.
* Never touch the validation fold or the test partition. Removing hard rows
  from an evaluation set does not improve a model, it only improves the
  reported number.

:func:`contamination_diagnostics` quantifies point 3 on the actual data by
reporting the flag rate the detector *would* have produced on the fraud class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from fraud_detection.config import OutlierConfig
from fraud_detection.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class OutlierReport:
    """Outcome of one outlier-filtering pass.

    Attributes:
        method: Detector used.
        contamination: Configured contamination rate.
        n_input: Rows presented to the filter.
        n_removed: Majority rows discarded.
        n_majority_in: Majority rows presented.
        n_minority_in: Minority rows presented (never removed).
        removed_fraction: ``n_removed / n_input``.
        minority_flag_rate: Counterfactual - the fraction of *fraud* rows the
            same detector would have flagged had it been applied to all rows.
            The headline number for why ``fit_on="majority"`` is mandatory.
    """

    method: str
    contamination: float
    n_input: int
    n_removed: int
    n_majority_in: int
    n_minority_in: int
    removed_fraction: float
    minority_flag_rate: float | None = None

    def summary(self) -> str:
        """Return a one-line human-readable summary."""
        tail = (
            f" | would have flagged {self.minority_flag_rate:.1%} of frauds if applied to all"
            if self.minority_flag_rate is not None
            else ""
        )
        return (
            f"{self.method}: removed {self.n_removed:,}/{self.n_majority_in:,} majority rows "
            f"({self.removed_fraction:.2%} of input); kept all {self.n_minority_in:,} frauds{tail}"
        )


def _build_detector(config: OutlierConfig) -> Any:
    """Instantiate the configured detector.

    Args:
        config: Outlier settings.

    Returns:
        An unfitted detector exposing ``fit`` and ``predict``.

    Raises:
        ValueError: If the method name is not recognised.
    """
    if config.method == "isolation_forest":
        # Isolation Forest isolates points by random axis-aligned splits; the
        # expected path length to isolate a point is short exactly when the
        # point sits in a sparse region. Linear in n, no distributional
        # assumption, and it degrades gracefully in 30 dimensions.
        return IsolationForest(
            n_estimators=200,
            contamination=config.contamination,
            max_samples="auto",
            random_state=config.random_state,
            n_jobs=-1,
        )
    if config.method == "elliptic_envelope":
        # Elliptic Envelope fits a robust (Minimum Covariance Determinant)
        # Gaussian and thresholds the Mahalanobis distance. Stronger assumption
        # - one elliptical mode - but it accounts for feature correlation,
        # which axis-aligned isolation does not.
        return EllipticEnvelope(
            contamination=config.contamination,
            support_fraction=0.9,
            random_state=config.random_state,
        )
    raise ValueError(f"Unknown outlier method: {config.method!r}")


class MajorityClassOutlierFilter:
    """Removes extreme majority-class rows while preserving every minority row.

    The filter is deliberately *not* a scikit-learn transformer. Transformers
    map rows to rows; this step changes the number of rows, which is only ever
    legitimate on training data. Keeping it outside the pipeline API makes it
    impossible to apply accidentally at predict time.

    Example:
        >>> filt = MajorityClassOutlierFilter(OutlierConfig(contamination=0.01))
        >>> x_clean, y_clean = filt.fit_resample(x_train, y_train)   # doctest: +SKIP
        >>> print(filt.report_.summary())                            # doctest: +SKIP

    Attributes:
        config: The settings in force.
        report_: Populated after :meth:`fit_mask` / :meth:`fit_resample`.
    """

    def __init__(self, config: OutlierConfig | None = None) -> None:
        """Initialise the filter.

        Args:
            config: Outlier settings; defaults to :class:`OutlierConfig`.
        """
        self.config = config or OutlierConfig()
        self.report_: OutlierReport | None = None
        self._detector: Any | None = None

    def fit_mask(
        self,
        features: pd.DataFrame | np.ndarray,
        target: pd.Series | np.ndarray,
        diagnostics: bool = True,
    ) -> np.ndarray:
        """Fit the detector and return a boolean keep-mask.

        Args:
            features: Training design matrix (raw or engineered; it is scaled
                internally for detection only).
            target: Binary target aligned to ``features``.
            diagnostics: Also score the minority class to populate
                ``minority_flag_rate``. Costs one extra ``predict`` call.

        Returns:
            Boolean array, ``True`` where the row should be kept. All minority
            rows are ``True``.

        Raises:
            ValueError: On length mismatch, or if the training data contains no
                majority-class rows.
        """
        x_values = _as_float_array(features)
        y_values = np.asarray(target).ravel()
        if len(x_values) != len(y_values):
            raise ValueError(f"Length mismatch: X has {len(x_values)}, y has {len(y_values)}.")

        keep = np.ones(len(y_values), dtype=bool)
        if not self.config.enabled or self.config.method == "none":
            self.report_ = OutlierReport(
                method="none",
                contamination=0.0,
                n_input=len(y_values),
                n_removed=0,
                n_majority_in=int((y_values == 0).sum()),
                n_minority_in=int((y_values == 1).sum()),
                removed_fraction=0.0,
            )
            return keep

        majority_idx = np.flatnonzero(y_values == 0)
        minority_idx = np.flatnonzero(y_values == 1)
        if majority_idx.size == 0:
            raise ValueError("No majority-class rows to fit the outlier detector on.")

        # Scale for detection only. Both detectors are distance-based, and the
        # raw Amount column would otherwise dominate the anomaly score. The
        # scaler is fitted on the training rows it is given - never on test.
        scaler = RobustScaler().fit(x_values[majority_idx])
        x_scaled = scaler.transform(x_values)

        fit_idx = _subsample(majority_idx, self.config.max_fit_samples, self.config.random_state)
        detector = _build_detector(self.config)
        detector.fit(x_scaled[fit_idx])
        self._detector = detector

        majority_pred = detector.predict(x_scaled[majority_idx])  # -1 outlier, +1 inlier
        keep[majority_idx] = majority_pred == 1

        minority_flag_rate: float | None = None
        if diagnostics and minority_idx.size:
            minority_pred = detector.predict(x_scaled[minority_idx])
            minority_flag_rate = float(np.mean(minority_pred == -1))

        n_removed = int((~keep).sum())
        self.report_ = OutlierReport(
            method=self.config.method,
            contamination=self.config.contamination,
            n_input=len(y_values),
            n_removed=n_removed,
            n_majority_in=int(majority_idx.size),
            n_minority_in=int(minority_idx.size),
            removed_fraction=n_removed / len(y_values),
            minority_flag_rate=minority_flag_rate,
        )
        logger.info(self.report_.summary())
        return keep

    def fit_resample(
        self,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Fit the detector and return the filtered training data.

        Args:
            features: Training design matrix.
            target: Binary target aligned to ``features``.

        Returns:
            ``(X_filtered, y_filtered)`` with contiguous integer indices.
        """
        keep = self.fit_mask(features, target)
        return (
            features.loc[keep].reset_index(drop=True),
            target.loc[keep].reset_index(drop=True),
        )


def contamination_diagnostics(
    features: pd.DataFrame,
    target: pd.Series,
    contamination_grid: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05),
    config: OutlierConfig | None = None,
) -> pd.DataFrame:
    """Quantify the cost of filtering on all rows versus majority rows only.

    For each contamination level this fits the detector on the majority class
    and reports (a) how many majority rows are discarded and (b) how many fraud
    rows the very same detector would have discarded had it been applied to the
    pooled data. Column (b) is the empirical argument for ``fit_on="majority"``.

    Args:
        features: Training design matrix.
        target: Binary target.
        contamination_grid: Contamination levels to sweep.
        config: Base settings; ``contamination`` is overridden per grid point.

    Returns:
        A dataframe with one row per contamination level.
    """
    base = config or OutlierConfig()
    rows: list[dict[str, float]] = []
    for contamination in contamination_grid:
        settings = OutlierConfig(
            method=base.method,
            contamination=contamination,
            fit_on=base.fit_on,
            max_fit_samples=base.max_fit_samples,
            random_state=base.random_state,
            enabled=True,
        )
        filt = MajorityClassOutlierFilter(settings)
        filt.fit_mask(features, target, diagnostics=True)
        report = filt.report_
        assert report is not None  # populated by fit_mask
        rows.append(
            {
                "contamination": contamination,
                "majority_removed": report.n_removed,
                "majority_removed_pct": 100 * report.n_removed / max(report.n_majority_in, 1),
                "fraud_flag_rate_pct": 100 * (report.minority_flag_rate or 0.0),
                "frauds_that_would_be_lost": round(
                    (report.minority_flag_rate or 0.0) * report.n_minority_in
                ),
            }
        )
    return pd.DataFrame(rows)


def _as_float_array(features: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Coerce input to a finite float array.

    Args:
        features: Design matrix.

    Returns:
        A 2-D float64 array.

    Raises:
        ValueError: If the array is not 2-D or contains non-finite values.
    """
    values = features.to_numpy(dtype=np.float64) if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D matrix, got shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Design matrix contains NaN or infinite values.")
    return values


def _subsample(indices: np.ndarray, max_samples: int, random_state: int) -> np.ndarray:
    """Return at most ``max_samples`` indices, sampled without replacement."""
    if indices.size <= max_samples:
        return indices
    rng = np.random.default_rng(random_state)
    return rng.choice(indices, size=max_samples, replace=False)


__all__ = [
    "MajorityClassOutlierFilter",
    "OutlierReport",
    "contamination_diagnostics",
]
