"""Dataset ingestion, schema validation, and partitioning."""

from __future__ import annotations

from fraud_detection.data.ingestion import (
    DatasetProfile,
    load_credit_card_data,
    profile_dataset,
    split_features_target,
    train_test_partition,
)

__all__ = [
    "DatasetProfile",
    "load_credit_card_data",
    "profile_dataset",
    "split_features_target",
    "train_test_partition",
]
