"""Tests for feature engineering and outlier suppression.

The critical invariant under test: **the outlier filter never removes a
minority-class row**, and never sees data it should not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import OutlierConfig
from fraud_detection.preprocessing.features import (
    build_preprocessor,
    engineer_features,
    engineered_feature_names,
)
from fraud_detection.preprocessing.outliers import (
    MajorityClassOutlierFilter,
    contamination_diagnostics,
)


def test_engineering_replaces_raw_columns(features_target) -> None:
    features, _ = features_target
    engineered = engineer_features(features)
    assert "Amount" not in engineered.columns
    assert "Time" not in engineered.columns
    assert {"Amount_log", "Hour_sin", "Hour_cos"}.issubset(engineered.columns)


def test_log_amount_is_correct(features_target) -> None:
    features, _ = features_target
    engineered = engineer_features(features)
    np.testing.assert_allclose(
        engineered["Amount_log"].to_numpy(), np.log1p(features["Amount"].to_numpy())
    )


def test_hour_encoding_is_cyclical(features_target) -> None:
    features, _ = features_target
    engineered = engineer_features(features)
    radius = engineered["Hour_sin"] ** 2 + engineered["Hour_cos"] ** 2
    np.testing.assert_allclose(radius.to_numpy(), 1.0, atol=1e-9)


def test_hour_encoding_wraps_midnight() -> None:
    frame = pd.DataFrame({"Time": [86_399.0, 1.0], "Amount": [1.0, 1.0]})
    engineered = engineer_features(frame)
    # One second before and one second after midnight must be adjacent.
    distance = np.hypot(
        engineered["Hour_sin"].iloc[0] - engineered["Hour_sin"].iloc[1],
        engineered["Hour_cos"].iloc[0] - engineered["Hour_cos"].iloc[1],
    )
    assert distance < 1e-3


def test_engineering_is_idempotent(features_target) -> None:
    features, _ = features_target
    once = engineer_features(features)
    twice = engineer_features(once)
    pd.testing.assert_frame_equal(once, twice)


def test_negative_amount_is_rejected(features_target) -> None:
    features, _ = features_target
    features = features.copy()
    features.loc[0, "Amount"] = -1.0
    with pytest.raises(ValueError, match="negative values"):
        engineer_features(features)


def test_engineering_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError):
        engineer_features(np.zeros((3, 3)))  # type: ignore[arg-type]


def test_preprocessor_scales_and_keeps_width(features_target) -> None:
    features, _ = features_target
    matrix = build_preprocessor().fit_transform(features)
    assert matrix.shape == (len(features), len(engineered_feature_names(features)))
    assert np.isfinite(matrix).all()
    # Component columns are standardised: near-zero mean, near-unit variance.
    assert abs(matrix.mean()) < 0.5


def test_outlier_filter_never_removes_fraud(features_target) -> None:
    features, target = features_target
    keep = MajorityClassOutlierFilter(OutlierConfig(contamination=0.05)).fit_mask(
        features, target
    )
    assert keep[target.to_numpy() == 1].all(), "A fraud row was filtered out."
    assert not keep.all(), "Nothing was filtered at 5% contamination."


def test_outlier_filter_removes_about_the_requested_fraction(features_target) -> None:
    features, target = features_target
    filt = MajorityClassOutlierFilter(OutlierConfig(contamination=0.05))
    filt.fit_mask(features, target)
    report = filt.report_
    assert report is not None
    assert report.n_removed == pytest.approx(0.05 * report.n_majority_in, rel=0.35)
    assert report.n_minority_in == int(target.sum())


def test_disabled_filter_is_a_no_op(features_target) -> None:
    features, target = features_target
    keep = MajorityClassOutlierFilter(OutlierConfig(enabled=False)).fit_mask(features, target)
    assert keep.all()


def test_fit_resample_returns_aligned_frames(features_target) -> None:
    features, target = features_target
    x_clean, y_clean = MajorityClassOutlierFilter(
        OutlierConfig(contamination=0.02)
    ).fit_resample(features, target)
    assert len(x_clean) == len(y_clean)
    assert len(x_clean) < len(features)
    assert int(y_clean.sum()) == int(target.sum())
    assert list(x_clean.index) == list(range(len(x_clean)))


def test_elliptic_envelope_backend_runs(features_target) -> None:
    features, target = features_target
    keep = MajorityClassOutlierFilter(
        OutlierConfig(method="elliptic_envelope", contamination=0.02, max_fit_samples=500)
    ).fit_mask(features, target)
    assert keep[target.to_numpy() == 1].all()


def test_unknown_method_is_rejected(features_target) -> None:
    features, target = features_target
    config = OutlierConfig(method="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown outlier method"):
        MajorityClassOutlierFilter(config).fit_mask(features, target)


def test_length_mismatch_is_rejected(features_target) -> None:
    features, target = features_target
    with pytest.raises(ValueError, match="Length mismatch"):
        MajorityClassOutlierFilter().fit_mask(features, target.iloc[:-5])


def test_contamination_diagnostics_shape(features_target) -> None:
    features, target = features_target
    table = contamination_diagnostics(features, target, contamination_grid=(0.01, 0.05))
    assert list(table.columns) == [
        "contamination",
        "majority_removed",
        "majority_removed_pct",
        "fraud_flag_rate_pct",
        "frauds_that_would_be_lost",
    ]
    assert len(table) == 2
    assert (table["fraud_flag_rate_pct"] >= 0).all()
