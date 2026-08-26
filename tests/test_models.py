"""Tests for the model zoo, the CV trainer, and the benchmark assembly."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from fraud_detection.config import (
    CVConfig,
    ExperimentConfig,
    OutlierConfig,
    ReductionConfig,
    SplitConfig,
)
from fraud_detection.data.ingestion import split_features_target, train_test_partition
from fraud_detection.evaluation.benchmark import build_benchmark_report, render_markdown_report
from fraud_detection.models.training import cross_validate_model, train_model
from fraud_detection.models.zoo import (
    MODEL_REGISTRY,
    build_estimator,
    build_model_pipeline,
    describe_models,
)
from tests.conftest import make_frame


@pytest.fixture
def fast_config() -> ExperimentConfig:
    """A configuration small enough for a unit test."""
    return ExperimentConfig(
        outliers=OutlierConfig(contamination=0.02, max_fit_samples=1_000),
        reduction=ReductionConfig(method="pca", n_components=10),
        cv=CVConfig(n_splits=3),
        run_tsne=False,
        run_ablations=False,
    )


def test_registry_covers_the_three_families() -> None:
    families = {spec.family for spec in MODEL_REGISTRY.values()}
    assert families == {"linear", "bagging", "boosting"}
    assert sum(spec.role == "champion" for spec in MODEL_REGISTRY.values()) == 1
    assert len(describe_models()) == len(MODEL_REGISTRY)


def test_unknown_model_key_is_rejected() -> None:
    with pytest.raises(KeyError, match="Unknown model"):
        build_estimator("svm")


def test_non_positive_class_weight_is_rejected() -> None:
    with pytest.raises(ValueError, match="scale_pos_weight must be positive"):
        build_estimator("xgboost", scale_pos_weight=0.0)


def test_scale_pos_weight_reaches_xgboost() -> None:
    estimator = build_estimator("xgboost", scale_pos_weight=577.0)
    assert estimator.get_params()["scale_pos_weight"] == pytest.approx(577.0)


@pytest.mark.parametrize("model_key", sorted(MODEL_REGISTRY))
def test_pipeline_structure(model_key: str) -> None:
    pipeline = build_model_pipeline(model_key, ReductionConfig(method="pca", n_components=5))
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["preprocess", "reduce", "clf"]


def test_pipeline_omits_reduction_when_disabled() -> None:
    pipeline = build_model_pipeline("xgboost", ReductionConfig(method="none"))
    assert list(pipeline.named_steps) == ["preprocess", "clf"]


def test_pipeline_fits_and_predicts(features_target) -> None:
    features, target = features_target
    pipeline = build_model_pipeline(
        "logistic_regression", ReductionConfig(method="pca", n_components=8)
    )
    pipeline.fit(features, target)
    proba = pipeline.predict_proba(features)[:, 1]
    assert proba.shape == (len(features),)
    assert ((proba >= 0.0) & (proba <= 1.0)).all()


def test_cross_validation_produces_oof_for_every_row(
    features_target, fast_config: ExperimentConfig
) -> None:
    features, target = features_target
    result = cross_validate_model("logistic_regression", features, target, fast_config)
    assert result.oof_proba.shape == (len(target),)
    # Every row must have been scored by a model that did not train on it.
    assert (result.oof_proba > 0).all()
    assert len(result.fold_pr_auc) == fast_config.cv.n_splits
    assert result.mean_pr_auc > target.mean()  # better than the no-skill baseline


def test_cross_validation_rejects_too_few_positives(fast_config: ExperimentConfig) -> None:
    frame = make_frame(n_rows=200, n_fraud=2)
    features, target = split_features_target(frame)
    with pytest.raises(ValueError, match="every fold needs at least one"):
        cross_validate_model("logistic_regression", features, target, fast_config)


def test_train_model_freezes_threshold_from_oof(
    features_target, fast_config: ExperimentConfig
) -> None:
    features, target = features_target
    x_train, x_test, y_train, y_test = train_test_partition(
        features, target, SplitConfig(test_size=0.3)
    )
    model = train_model(
        "logistic_regression",
        x_train,
        y_train,
        x_test,
        y_test,
        fast_config,
        train_amounts=x_train["Amount"].to_numpy(),
        test_amounts=x_test["Amount"].to_numpy(),
    )
    assert 0.0 <= model.threshold <= 1.0
    assert model.oof_metrics.threshold == model.test_metrics.threshold
    assert model.test_metrics.n_samples == len(y_test)
    assert model.test_proba.shape == (len(y_test),)


def test_benchmark_report_and_markdown(features_target, fast_config: ExperimentConfig) -> None:
    features, target = features_target
    x_train, x_test, y_train, y_test = train_test_partition(
        features, target, SplitConfig(test_size=0.3)
    )
    models = [
        train_model(key, x_train, y_train, x_test, y_test, fast_config,
                    train_amounts=x_train["Amount"].to_numpy(),
                    test_amounts=x_test["Amount"].to_numpy())
        for key in ("logistic_regression", "xgboost")
    ]
    config = ExperimentConfig(
        baseline_models=("logistic_regression",),
        champion_model="xgboost",
        cv=fast_config.cv,
        reduction=fast_config.reduction,
        outliers=fast_config.outliers,
    )
    report = build_benchmark_report(models, y_test.to_numpy(), config, n_bootstrap=25)

    assert len(report.results_frame) == 2
    assert set(report.lift_frame["baseline_key"]) == {"logistic_regression", "baseline_mean"}
    assert report.headline_frame().shape[0] == 3

    markdown = render_markdown_report(report)
    assert "Benchmark report" in markdown
    assert "Relative lift" in markdown


def test_benchmark_requires_the_champion(features_target, fast_config: ExperimentConfig) -> None:
    features, target = features_target
    x_train, x_test, y_train, y_test = train_test_partition(
        features, target, SplitConfig(test_size=0.3)
    )
    model = train_model("logistic_regression", x_train, y_train, x_test, y_test, fast_config,
                        train_amounts=x_train["Amount"].to_numpy(),
                        test_amounts=x_test["Amount"].to_numpy())
    with pytest.raises(ValueError, match="not among trained models"):
        build_benchmark_report([model], y_test.to_numpy(), ExperimentConfig(), n_bootstrap=0)


def test_no_leakage_between_fold_fit_and_validation(
    features_target, fast_config: ExperimentConfig
) -> None:
    """OOF scores must be strictly worse than in-sample scores.

    If the preprocessing chain leaked, out-of-fold performance would match the
    in-sample fit, which is the signature this test is designed to catch.
    """
    features, target = features_target
    result = cross_validate_model("random_forest", features, target, fast_config)

    pipeline = build_model_pipeline("random_forest", fast_config.reduction)
    pipeline.fit(features, target)
    in_sample = pipeline.predict_proba(features)[:, 1]

    from sklearn.metrics import average_precision_score

    assert average_precision_score(target, in_sample) > average_precision_score(
        target, result.oof_proba
    )
