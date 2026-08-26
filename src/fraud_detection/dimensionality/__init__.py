"""Linear feature extraction (PCA / Truncated SVD) and non-linear visualisation (t-SNE)."""

from __future__ import annotations

from fraud_detection.dimensionality.reduction import (
    build_reducer,
    compare_pca_svd,
    components_for_variance,
    variance_curve,
)
from fraud_detection.dimensionality.visualization import (
    TSNEEmbedding,
    compute_pca_embedding,
    compute_tsne_embedding,
    plot_manifold_comparison,
    plot_tsne_2d,
    plot_tsne_3d,
    plot_variance_curve,
    stratified_subsample,
)

__all__ = [
    "TSNEEmbedding",
    "build_reducer",
    "compare_pca_svd",
    "components_for_variance",
    "compute_pca_embedding",
    "compute_tsne_embedding",
    "plot_manifold_comparison",
    "plot_tsne_2d",
    "plot_tsne_3d",
    "plot_variance_curve",
    "stratified_subsample",
    "variance_curve",
]
