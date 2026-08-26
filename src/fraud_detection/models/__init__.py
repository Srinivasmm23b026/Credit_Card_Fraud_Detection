"""Model zoo and the imbalance-aware cross-validation trainer."""

from __future__ import annotations

from fraud_detection.models.training import (
    CVResult,
    TrainedModel,
    cross_validate_model,
    fit_final_model,
    train_model,
)
from fraud_detection.models.zoo import (
    MODEL_REGISTRY,
    ModelSpec,
    build_estimator,
    build_model_pipeline,
    describe_models,
)

__all__ = [
    "MODEL_REGISTRY",
    "CVResult",
    "ModelSpec",
    "TrainedModel",
    "build_estimator",
    "build_model_pipeline",
    "cross_validate_model",
    "describe_models",
    "fit_final_model",
    "train_model",
]
