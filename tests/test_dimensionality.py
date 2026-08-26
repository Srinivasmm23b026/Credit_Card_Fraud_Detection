"""Tests for PCA / Truncated SVD and the t-SNE visualisation helpers."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.decomposition import PCA, TruncatedSVD

from fraud_detection.config import ReductionConfig, TSNEConfig
from fraud_detection.dimensionality.reduction import (
    build_reducer,
    compare_pca_svd,
    components_for_variance,
    variance_curve,
)
from fraud_detection.dimensionality.visualization import (
    compute_tsne_embedding,
    stratified_subsample,
)
from fraud_detection.preprocessing.features import build_preprocessor


@pytest.fixture
def scaled(features_target) -> np.ndarray:
    features, _ = features_target
    return np.asarray(build_preprocessor().fit_transform(features), dtype=np.float64)


def test_build_reducer_returns_expected_types() -> None:
    assert isinstance(build_reducer(ReductionConfig(method="pca")), PCA)
    assert isinstance(
        build_reducer(ReductionConfig(method="svd", n_components=5)), TruncatedSVD
    )
    assert build_reducer(ReductionConfig(method="none")) is None


def test_svd_rejects_variance_fraction() -> None:
    with pytest.raises(ValueError, match="TruncatedSVD requires an integer"):
        build_reducer(ReductionConfig(method="svd", n_components=0.95))


def test_unknown_reduction_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown reduction method"):
        build_reducer(ReductionConfig(method="umap"))  # type: ignore[arg-type]


def test_variance_curve_is_monotone_and_sums_to_one(scaled: np.ndarray) -> None:
    curve = variance_curve(scaled)
    assert np.all(np.diff(curve["cumulative"]) >= -1e-12)
    assert curve["cumulative"][-1] == pytest.approx(1.0, abs=1e-6)
    assert len(curve["components"]) == scaled.shape[1]


def test_components_for_variance_picks_smallest_rank() -> None:
    cumulative = np.array([0.4, 0.7, 0.91, 0.96, 0.99])
    assert components_for_variance(cumulative, 0.95) == 4
    assert components_for_variance(cumulative, 0.90) == 3


def test_components_for_variance_rejects_bad_threshold() -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        components_for_variance(np.array([0.5, 1.0]), 1.5)


def test_pca_and_svd_agree_on_centred_data(scaled: np.ndarray) -> None:
    result = compare_pca_svd(scaled, n_components=10)
    # The preprocessor centres the data, so the two factorisations must match.
    assert result["pca"]["explained_variance_ratio"] == pytest.approx(
        result["svd"]["explained_variance_ratio"], abs=0.02
    )
    assert result["pca"]["reconstruction_mse"] == pytest.approx(
        result["svd"]["reconstruction_mse"], abs=0.02
    )


def test_compare_rejects_impossible_rank(scaled: np.ndarray) -> None:
    with pytest.raises(ValueError, match="n_components must be in"):
        compare_pca_svd(scaled, n_components=scaled.shape[1] + 5)


def test_subsample_keeps_every_fraud(scaled: np.ndarray, features_target) -> None:
    _, target = features_target
    subset_x, subset_y = stratified_subsample(scaled, target.to_numpy(), n_majority=100)
    assert int(subset_y.sum()) == int(target.sum())
    assert len(subset_x) == int(target.sum()) + 100


def test_subsample_rejects_bad_size(scaled: np.ndarray, features_target) -> None:
    _, target = features_target
    with pytest.raises(ValueError, match="n_majority must be positive"):
        stratified_subsample(scaled, target.to_numpy(), n_majority=0)


def test_tsne_embedding_shape_and_labels(scaled: np.ndarray, features_target) -> None:
    _, target = features_target
    config = TSNEConfig(n_majority_samples=200, n_iter=250, perplexity=15.0)
    embedding = compute_tsne_embedding(scaled, target.to_numpy(), config)
    assert embedding.n_components == 2
    assert embedding.coordinates.shape[0] == len(embedding.labels)
    assert embedding.kl_divergence is not None and embedding.kl_divergence > 0


def test_tsne_rejects_four_dimensions(scaled: np.ndarray, features_target) -> None:
    _, target = features_target
    with pytest.raises(ValueError, match="2 or 3 components"):
        compute_tsne_embedding(scaled, target.to_numpy(), TSNEConfig(n_components=4))
