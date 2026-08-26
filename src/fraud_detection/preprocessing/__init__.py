"""Leakage-safe feature engineering, scaling, and outlier suppression."""

from __future__ import annotations

from fraud_detection.preprocessing.features import (
    build_preprocessor,
    engineer_features,
    engineered_feature_names,
)
from fraud_detection.preprocessing.outliers import (
    MajorityClassOutlierFilter,
    OutlierReport,
    contamination_diagnostics,
)

__all__ = [
    "MajorityClassOutlierFilter",
    "OutlierReport",
    "build_preprocessor",
    "contamination_diagnostics",
    "engineer_features",
    "engineered_feature_names",
]
