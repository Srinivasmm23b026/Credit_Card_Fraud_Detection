"""Tests for schema validation, cleaning, and partitioning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.config import DataConfig, SplitConfig
from fraud_detection.data.ingestion import (
    load_credit_card_data,
    profile_dataset,
    split_features_target,
    train_test_partition,
)
from tests.conftest import make_frame


def _write(frame: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "creditcard.csv"
    frame.to_csv(path, index=False)
    return path


def test_missing_file_raises_with_download_hint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="kaggle"):
        load_credit_card_data(DataConfig(csv_path=tmp_path / "absent.csv"))


def test_missing_columns_are_rejected(tmp_path: Path, frame: pd.DataFrame) -> None:
    path = _write(frame.drop(columns=["V7"]), tmp_path)
    with pytest.raises(ValueError, match="Missing expected columns"):
        load_credit_card_data(DataConfig(csv_path=path))


def test_non_binary_target_is_rejected(tmp_path: Path, frame: pd.DataFrame) -> None:
    frame.loc[0, "Class"] = 2
    path = _write(frame, tmp_path)
    with pytest.raises(ValueError, match="must be binary"):
        load_credit_card_data(DataConfig(csv_path=path))


def test_missing_values_are_rejected(tmp_path: Path, frame: pd.DataFrame) -> None:
    frame.loc[3, "V1"] = None
    path = _write(frame, tmp_path)
    with pytest.raises(ValueError, match="missing values"):
        load_credit_card_data(DataConfig(csv_path=path))


def test_duplicates_are_dropped(tmp_path: Path, frame: pd.DataFrame) -> None:
    duplicated = pd.concat([frame, frame.head(10)], ignore_index=True)
    path = _write(duplicated, tmp_path)
    loaded = load_credit_card_data(DataConfig(csv_path=path))
    assert len(loaded) == len(frame)
    assert not loaded.duplicated().any()


def test_duplicates_retained_when_disabled(tmp_path: Path, frame: pd.DataFrame) -> None:
    duplicated = pd.concat([frame, frame.head(10)], ignore_index=True)
    path = _write(duplicated, tmp_path)
    loaded = load_credit_card_data(DataConfig(csv_path=path, drop_duplicates=False))
    assert len(loaded) == len(frame) + 10


def test_profile_reports_imbalance(frame: pd.DataFrame) -> None:
    profile = profile_dataset(frame)
    assert profile.n_positives == 40
    assert profile.n_rows == 2_000
    assert profile.imbalance_ratio == pytest.approx((2_000 - 40) / 40)
    assert 0 < profile.positive_rate < 0.05


def test_stratified_split_preserves_positive_rate(
    features_target: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = features_target
    x_train, x_test, y_train, y_test = train_test_partition(
        features, target, SplitConfig(strategy="stratified", test_size=0.25)
    )
    assert len(x_train) + len(x_test) == len(features)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.005)
    assert y_test.sum() > 0


def test_temporal_split_is_ordered_in_time(
    features_target: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = features_target
    x_train, x_test, _, _ = train_test_partition(
        features, target, SplitConfig(strategy="temporal", test_size=0.25)
    )
    assert x_train["Time"].max() <= x_test["Time"].min()


def test_temporal_split_requires_time_column(
    features_target: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = features_target
    with pytest.raises(ValueError, match="Temporal split needs column"):
        train_test_partition(
            features.drop(columns=["Time"]), target, SplitConfig(strategy="temporal")
        )


def test_split_features_target_removes_label(frame: pd.DataFrame) -> None:
    features, target = split_features_target(frame)
    assert "Class" not in features.columns
    assert len(target) == len(frame)


def test_split_rejects_partition_without_positives() -> None:
    frame = make_frame(n_rows=200, n_fraud=2)
    features, target = split_features_target(frame)
    # A stratified split with 2 positives and a tiny test fraction leaves the
    # test partition empty of fraud, which must fail loudly.
    with pytest.raises(ValueError, match="no fraud cases"):
        train_test_partition(features, target, SplitConfig(test_size=0.01))
