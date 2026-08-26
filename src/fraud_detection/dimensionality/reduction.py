r"""Phase 3a - Linear dimensionality reduction: PCA and Truncated SVD.

PCA versus Truncated SVD
========================

Both factorise the design matrix, and on **centred** data they are numerically
the same operation. PCA is the eigendecomposition of the covariance matrix

.. math::
    \Sigma = \frac{1}{n-1} X_c^\top X_c, \qquad X_c = X - \mathbf{1}\bar{x}^\top

while Truncated SVD factorises the data matrix directly,
:math:`X \approx U_k S_k V_k^\top`, **without subtracting the mean**. The
consequences of that one difference:

* **PCA maximises variance about the centroid.** Its first component is the
  direction of greatest spread *within* the cloud.
* **Truncated SVD maximises energy about the origin.** If the data is not
  centred, its first component largely points *at the centroid* - it spends a
  component describing where the cloud sits rather than how it is shaped.
* **SVD never forms** :math:`X^\top X` **and never densifies a sparse matrix**,
  which is why it is the correct choice for high-dimensional sparse features
  (TF-IDF, one-hot merchant IDs, device fingerprints) where explicit centring
  would blow up memory.

On this dataset the inputs are dense and standardised, so the two agree closely;
Truncated SVD is retained as a first-class option because a production fraud
system inevitably grows sparse categorical features, and the swap should be a
config change rather than a rewrite.

What reduction buys, and what it costs
--------------------------------------
Keeping :math:`k` components with cumulative explained variance
:math:`\rho` discards :math:`1-\rho` of the variance. That discarded fraction is
mostly noise directions along which the classes do not differ - so linear and
distance-based models gain a better-conditioned, decorrelated input. But
variance is an **unsupervised** criterion: a low-variance direction can still be
highly discriminative. Under a 1:577 imbalance the between-class scatter term is
weighted by :math:`\pi(1-\pi) \approx 0.0017`, so a fraud-discriminative
direction can easily sit below the variance cutoff and be truncated away. This
is the central tension the ablation in :mod:`fraud_detection.pipeline`
quantifies rather than assumes - and the main reason axis-aligned tree ensembles
are usually run on the unreduced features.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD

from fraud_detection.config import ReductionConfig
from fraud_detection.logging_utils import get_logger

logger = get_logger(__name__)


def build_reducer(config: ReductionConfig | None = None) -> Any | None:
    """Instantiate the configured dimensionality reducer.

    Args:
        config: Reduction settings.

    Returns:
        An unfitted transformer, or ``None`` when reduction is disabled (the
        caller is expected to skip the pipeline step entirely).

    Raises:
        ValueError: If the method is unknown, or a variance-fraction
            ``n_components`` is requested for Truncated SVD, which only accepts
            an integer rank.
    """
    cfg = config or ReductionConfig()

    if cfg.method == "none":
        return None
    if cfg.method == "pca":
        return PCA(
            n_components=cfg.n_components,
            whiten=cfg.whiten,
            svd_solver="auto",
            random_state=cfg.random_state,
        )
    if cfg.method == "svd":
        if isinstance(cfg.n_components, float):
            raise ValueError(
                "TruncatedSVD requires an integer n_components; a variance fraction "
                f"({cfg.n_components}) is only supported by PCA. Use "
                "components_for_variance() to convert one to the other."
            )
        return TruncatedSVD(
            n_components=cfg.n_components,
            algorithm="randomized",
            random_state=cfg.random_state,
        )
    raise ValueError(f"Unknown reduction method: {cfg.method!r}")


def variance_curve(features: np.ndarray, random_state: int = 42) -> dict[str, np.ndarray]:
    """Compute the full PCA spectrum of a scaled matrix.

    Args:
        features: Scaled, dense design matrix of shape ``(n_samples, n_features)``.
        random_state: Seed for the solver.

    Returns:
        Dictionary with ``"explained"`` (per-component ratio), ``"cumulative"``
        (running total) and ``"components"`` (1-indexed component numbers).

    Raises:
        ValueError: If ``features`` is not 2-D.
    """
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2-D matrix, got shape {matrix.shape}.")

    pca = PCA(n_components=None, random_state=random_state).fit(matrix)
    explained = pca.explained_variance_ratio_
    return {
        "components": np.arange(1, len(explained) + 1),
        "explained": explained,
        "cumulative": np.cumsum(explained),
    }


def components_for_variance(cumulative: np.ndarray, threshold: float = 0.95) -> int:
    """Return the smallest rank whose cumulative explained variance meets a target.

    Args:
        cumulative: Monotone cumulative explained-variance array.
        threshold: Target fraction in (0, 1].

    Returns:
        The 1-indexed component count.

    Raises:
        ValueError: If the threshold is outside (0, 1].
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}.")
    return int(np.searchsorted(np.asarray(cumulative), threshold) + 1)


def compare_pca_svd(
    features: np.ndarray,
    n_components: int,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Benchmark PCA against Truncated SVD at a fixed rank.

    Reports, for each method, the fraction of variance retained, the mean
    squared reconstruction error, and the fit time. On centred input the two
    should agree to within solver tolerance; a large gap is a reliable signal
    that the input was not centred.

    Args:
        features: Scaled, dense design matrix.
        n_components: Rank to compare at.
        random_state: Seed for both solvers.

    Returns:
        Nested dictionary keyed by ``"pca"`` and ``"svd"``.

    Raises:
        ValueError: If ``n_components`` exceeds the feature count.
    """
    matrix = np.asarray(features, dtype=np.float64)
    n_features = matrix.shape[1]
    if not 1 <= n_components <= n_features:
        raise ValueError(f"n_components must be in [1, {n_features}], got {n_components}.")

    results: dict[str, dict[str, float]] = {}
    for name, model in (
        ("pca", PCA(n_components=n_components, random_state=random_state)),
        ("svd", TruncatedSVD(n_components=n_components, random_state=random_state)),
    ):
        start = time.perf_counter()
        projected = model.fit_transform(matrix)
        elapsed = time.perf_counter() - start
        reconstructed = model.inverse_transform(projected)
        results[name] = {
            "n_components": float(n_components),
            "explained_variance_ratio": float(model.explained_variance_ratio_.sum()),
            "reconstruction_mse": float(np.mean((matrix - reconstructed) ** 2)),
            "fit_seconds": float(elapsed),
        }
        logger.info(
            "%s(k=%d): variance retained %.4f | reconstruction MSE %.5f | %.2fs",
            name.upper(),
            n_components,
            results[name]["explained_variance_ratio"],
            results[name]["reconstruction_mse"],
            elapsed,
        )
    return results


__all__ = [
    "build_reducer",
    "compare_pca_svd",
    "components_for_variance",
    "variance_curve",
]
