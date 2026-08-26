"""The end-to-end experiment orchestrator.

Execution order, and the reason for it::

    1  ingest + validate            schema contract, duplicate removal
    2  split                        test partition sealed here, touched once at step 8
    3  outlier diagnostics          quantify the majority-only filtering rule
    4  PCA / SVD analysis           variance spectrum, rank selection, method parity
    5  t-SNE visualisation          visual evidence of class separability
    6  train + cross-validate       per model: fold-safe filter, fit, OOF probabilities
    7  freeze thresholds            selected on OOF predictions only
    8  score the test partition     the single time the held-out data is used
    9  benchmark + uplift           measured lift with bootstrap intervals
    10 ablations                    does each architectural choice actually pay?

Steps 3-5 are analysis, not fitting: nothing they compute feeds a model. They
run on the *training* partition regardless, so the narrative in the report is
never derived from data the models were forbidden to see.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Head-less rendering; figures go to disk, not a window.

import matplotlib.pyplot as plt  # noqa: E402

from fraud_detection.config import ExperimentConfig, ReductionConfig  # noqa: E402
from fraud_detection.data.ingestion import (  # noqa: E402
    DatasetProfile,
    load_credit_card_data,
    profile_dataset,
    split_features_target,
    train_test_partition,
)
from fraud_detection.dimensionality.reduction import (  # noqa: E402
    compare_pca_svd,
    components_for_variance,
    variance_curve,
)
from fraud_detection.dimensionality.visualization import (  # noqa: E402
    compute_pca_embedding,
    compute_tsne_embedding,
    plot_manifold_comparison,
    plot_tsne_2d,
    plot_tsne_3d,
    plot_variance_curve,
)
from fraud_detection.evaluation.benchmark import (  # noqa: E402
    BenchmarkReport,
    build_benchmark_report,
    save_report,
)
from fraud_detection.evaluation.plots import (  # noqa: E402
    plot_confusion_matrices,
    plot_cv_stability,
    plot_metric_comparison,
    plot_precision_recall_curves,
    plot_threshold_sweep,
    plot_uplift,
)
from fraud_detection.logging_utils import configure_logging, get_logger, timed  # noqa: E402
from fraud_detection.models.training import (  # noqa: E402
    TrainedModel,
    cross_validate_model,
    extract_feature_importance,
    train_model,
)
from fraud_detection.models.zoo import MODEL_REGISTRY  # noqa: E402
from fraud_detection.preprocessing.features import build_preprocessor  # noqa: E402
from fraud_detection.preprocessing.outliers import contamination_diagnostics  # noqa: E402
from fraud_detection.config import OutlierConfig  # noqa: E402

logger = get_logger(__name__)


@dataclass
class PipelineArtifacts:
    """Everything one experiment run produced.

    Attributes:
        profile: Dataset profile after cleaning.
        models: Trained models keyed by registry key.
        report: The assembled benchmark.
        figures: Figure name to path.
        tables: Table name to path.
        manifest: Reproducibility manifest (config, versions, data hash).
    """

    profile: DatasetProfile
    models: dict[str, TrainedModel]
    report: BenchmarkReport
    figures: dict[str, Path] = field(default_factory=dict)
    tables: dict[str, Path] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)


def _file_digest(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file.

    Args:
        path: File to hash.
        chunk_size: Read buffer size.

    Returns:
        Hex digest, so a report can be tied to an exact input file.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment_manifest(config: ExperimentConfig, profile: DatasetProfile) -> dict[str, Any]:
    """Assemble the reproducibility manifest.

    Args:
        config: The configuration in force.
        profile: Dataset profile.

    Returns:
        A JSON-serialisable manifest.
    """
    import sklearn
    import xgboost

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset": {
            "path": str(config.data.csv_path),
            "sha256": _file_digest(Path(config.data.csv_path)),
            **{
                key: value
                for key, value in vars(profile).items()
            },
        },
        "config": config.to_dict(),
    }


def run_analysis_phase(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    config: ExperimentConfig,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Run the pre-modelling analysis: outliers, PCA/SVD, t-SNE.

    Args:
        x_train: Training design matrix.
        y_train: Training target.
        config: Experiment configuration.

    Returns:
        Tuple of ``(figure_paths, analysis_tables)``.
    """
    figures: dict[str, Path] = {}
    analysis: dict[str, Any] = {}
    config.output.ensure_dirs()

    # --- Phase 2 diagnostics: why the detector only ever sees the majority ---
    with timed("Outlier contamination diagnostics", logger):
        diagnostics = contamination_diagnostics(
            x_train, y_train, config=OutlierConfig(method=config.outliers.method)
        )
    analysis["outlier_diagnostics"] = diagnostics
    logger.info("Contamination sweep:\n%s", diagnostics.to_string(index=False))

    # --- Phase 3: the linear spectrum, computed on scaled training features ---
    scaled = build_preprocessor(engineer=True).fit_transform(x_train)
    scaled = np.asarray(scaled, dtype=np.float64)

    with timed("PCA variance spectrum", logger):
        curve = variance_curve(scaled, random_state=config.random_state)
    k_95 = components_for_variance(curve["cumulative"], 0.95)
    analysis["variance_curve"] = pd.DataFrame(
        {
            "component": curve["components"],
            "explained_variance_ratio": curve["explained"],
            "cumulative_explained_variance": curve["cumulative"],
        }
    )
    analysis["k_for_95pct"] = k_95
    logger.info(
        "%d of %d components retain 95%% of variance — the spectrum is flat, so "
        "reduction buys conditioning, not compression.",
        k_95,
        scaled.shape[1],
    )

    figures["variance_curve"] = config.output.figures_dir / "01_pca_variance_curve.png"
    plot_variance_curve(curve, 0.95, figures["variance_curve"], config.output.dpi)
    plt.close("all")

    with timed("PCA vs Truncated SVD parity check", logger):
        comparison = compare_pca_svd(scaled, k_95, random_state=config.random_state)
    analysis["pca_svd_comparison"] = pd.DataFrame(comparison).T.reset_index(names="method")

    # --- Phase 3b: t-SNE ---
    if config.run_tsne:
        with timed("t-SNE embeddings", logger):
            tsne_2d = compute_tsne_embedding(scaled, y_train.to_numpy(), config.tsne)
            pca_2d = compute_pca_embedding(scaled, y_train.to_numpy(), config.tsne)

            figures["tsne_2d"] = config.output.figures_dir / "02_tsne_2d.png"
            plot_tsne_2d(tsne_2d, figures["tsne_2d"], config.output.dpi)

            figures["manifold_comparison"] = (
                config.output.figures_dir / "03_pca_vs_tsne.png"
            )
            plot_manifold_comparison(
                pca_2d, tsne_2d, figures["manifold_comparison"], config.output.dpi
            )

            tsne_3d_config = type(config.tsne)(
                n_components=3,
                perplexity=config.tsne.perplexity,
                learning_rate=config.tsne.learning_rate,
                n_iter=config.tsne.n_iter,
                init=config.tsne.init,
                pca_preprocess_components=config.tsne.pca_preprocess_components,
                n_majority_samples=config.tsne.n_majority_samples,
                random_state=config.tsne.random_state,
            )
            tsne_3d = compute_tsne_embedding(scaled, y_train.to_numpy(), tsne_3d_config)
            figures["tsne_3d"] = config.output.figures_dir / "04_tsne_3d.png"
            plot_tsne_3d(tsne_3d, figures["tsne_3d"], config.output.dpi)

            analysis["tsne_kl_divergence_2d"] = tsne_2d.kl_divergence
            analysis["tsne_kl_divergence_3d"] = tsne_3d.kl_divergence
            plt.close("all")
    else:
        logger.info("t-SNE skipped by configuration.")

    return figures, analysis


def run_ablations(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    config: ExperimentConfig,
    model_keys: Sequence[str],
) -> pd.DataFrame:
    """Measure whether each architectural choice actually pays.

    Each architectural switch is varied against the shipped default and scored
    by out-of-fold PR-AUC. This is what turns "we applied PCA" into "PCA cost
    the tree models X points and bought the linear model Y" - the difference
    between a pipeline and a ritual.

    The variants deliberately include the *conventional* settings this project
    rejected (PCA at 95 % retained variance, outlier contamination at 1 %), so
    every run re-derives the evidence for the defaults rather than asking the
    reader to trust a paragraph of prose.

    Args:
        x_train: Training design matrix.
        y_train: Training target.
        config: Base configuration.
        model_keys: Models to ablate.

    Returns:
        One row per (model, variant) combination.
    """
    rows: list[dict[str, Any]] = []
    base_contamination = config.outliers.contamination
    variants: list[tuple[str, ReductionConfig, bool, float]] = [
        ("default (no reduction, light filter)", config.reduction, True, base_contamination),
        ("PCA(0.95) instead", ReductionConfig(method="pca", n_components=0.95), True,
         base_contamination),
        ("conventional 1% outlier filter", config.reduction, True, 0.01),
        ("no outlier filter", config.reduction, False, base_contamination),
    ]

    for model_key in model_keys:
        for label, reduction, outliers_on, contamination in variants:
            variant_config = ExperimentConfig(
                data=config.data,
                split=config.split,
                outliers=OutlierConfig(
                    method=config.outliers.method,
                    contamination=contamination,
                    fit_on=config.outliers.fit_on,
                    max_fit_samples=config.outliers.max_fit_samples,
                    random_state=config.outliers.random_state,
                    enabled=outliers_on,
                ),
                reduction=reduction,
                cv=config.cv,
                cost=config.cost,
                threshold=config.threshold,
                output=config.output,
                run_tsne=False,
                run_ablations=False,
                random_state=config.random_state,
            )
            with timed(f"Ablation [{model_key}] {label}", logger):
                result = cross_validate_model(model_key, x_train, y_train, variant_config)
            rows.append(
                {
                    "model": MODEL_REGISTRY[model_key].display_name,
                    "key": model_key,
                    "variant": label,
                    "reduction": variant_config.reduction.method,
                    "outlier_filter": outliers_on,
                    "contamination": contamination if outliers_on else 0.0,
                    "cv_pr_auc_mean": result.mean_pr_auc,
                    "cv_pr_auc_std": result.std_pr_auc,
                    "fit_seconds": result.total_fit_seconds,
                }
            )

    frame = pd.DataFrame(rows)
    logger.info("Ablation grid:\n%s", frame.to_string(index=False))
    return frame


def run_experiment(
    config: ExperimentConfig | None = None,
    model_keys: Sequence[str] | None = None,
    target_lift_pct: float = 10.0,
    n_bootstrap: int = 500,
) -> PipelineArtifacts:
    """Execute the full pipeline and write every artefact.

    Args:
        config: Experiment configuration; defaults are production-sensible.
        model_keys: Models to train. Defaults to the full registry.
        target_lift_pct: Uplift target the benchmark is judged against.
        n_bootstrap: Bootstrap resamples for the lift intervals.

    Returns:
        A populated :class:`PipelineArtifacts`.

    Raises:
        FileNotFoundError: If the dataset is missing.
        ValueError: If the configuration is internally inconsistent.
    """
    cfg = config or ExperimentConfig()
    keys = list(model_keys or MODEL_REGISTRY.keys())
    cfg.output.ensure_dirs()
    configure_logging(log_file=cfg.output.root / "run.log")

    logger.info("=" * 78)
    logger.info("Credit card fraud detection — end-to-end run")
    logger.info("=" * 78)

    # --- 1. Ingest -----------------------------------------------------------
    frame = load_credit_card_data(cfg.data)
    profile = profile_dataset(frame, cfg.data)
    features, target = split_features_target(frame, cfg.data)

    # --- 2. Split (the test partition is sealed until step 8) ----------------
    x_train, x_test, y_train, y_test = train_test_partition(
        features, target, cfg.split, cfg.data.time_column
    )
    train_amounts = x_train[cfg.data.amount_column].to_numpy(dtype=np.float64)
    test_amounts = x_test[cfg.data.amount_column].to_numpy(dtype=np.float64)

    # --- 3-5. Analysis phases ------------------------------------------------
    figures, analysis = run_analysis_phase(x_train, y_train, cfg)

    # --- 6-8. Train, freeze thresholds, score the test partition -------------
    models: dict[str, TrainedModel] = {}
    for model_key in keys:
        logger.info("-" * 78)
        logger.info("Training %s", MODEL_REGISTRY[model_key].display_name)
        logger.info("-" * 78)
        models[model_key] = train_model(
            model_key,
            x_train,
            y_train,
            x_test,
            y_test,
            cfg,
            train_amounts=train_amounts,
            test_amounts=test_amounts,
        )

    ordered = [models[key] for key in keys]

    # --- 9. Benchmark and uplift --------------------------------------------
    report = build_benchmark_report(
        ordered, y_test.to_numpy(), cfg, target_lift_pct, n_bootstrap
    )

    # --- 10. Ablations -------------------------------------------------------
    if cfg.run_ablations:
        report.extras["ablation_grid"] = run_ablations(x_train, y_train, cfg, keys)

    report.extras["outlier_diagnostics"] = analysis["outlier_diagnostics"]
    report.extras["pca_svd_comparison"] = analysis["pca_svd_comparison"]
    report.extras["variance_curve"] = analysis["variance_curve"]

    importance = extract_feature_importance(models[cfg.champion_model])
    if importance is not None:
        report.extras["champion_feature_importance"] = importance

    # --- Figures -------------------------------------------------------------
    with timed("Rendering evaluation figures", logger):
        figures["precision_recall"] = cfg.output.figures_dir / "05_precision_recall.png"
        plot_precision_recall_curves(
            ordered, y_test.to_numpy(), figures["precision_recall"], cfg.output.dpi
        )

        figures["confusion_matrices"] = cfg.output.figures_dir / "06_confusion_matrices.png"
        plot_confusion_matrices(ordered, figures["confusion_matrices"], cfg.output.dpi)

        figures["metric_comparison"] = cfg.output.figures_dir / "07_metric_comparison.png"
        plot_metric_comparison(
            ordered, ("precision", "recall", "f1", "pr_auc"),
            figures["metric_comparison"], cfg.output.dpi,
        )

        lift_plot_frame = report.lift_frame
        lift_plot_frame = lift_plot_frame[
            lift_plot_frame["metric"].isin(("precision", "recall", "f1"))
        ].copy()
        lift_plot_frame["metric"] = (
            lift_plot_frame["metric"].str.replace("_", " ").str.title()
            + " vs "
            + lift_plot_frame["baseline_key"].str.replace("_", " ")
        )
        figures["uplift"] = cfg.output.figures_dir / "08_relative_lift.png"
        plot_uplift(lift_plot_frame, target_lift_pct, figures["uplift"], cfg.output.dpi)

        figures["threshold_sweep"] = cfg.output.figures_dir / "09_threshold_sweep.png"
        plot_threshold_sweep(
            models[cfg.champion_model], y_test.to_numpy(),
            figures["threshold_sweep"], cfg.output.dpi,
        )

        figures["cv_stability"] = cfg.output.figures_dir / "10_cv_stability.png"
        plot_cv_stability(ordered, figures["cv_stability"], cfg.output.dpi)
        plt.close("all")

    # --- Persistence ---------------------------------------------------------
    tables = save_report(report, cfg.output.reports_dir)

    if cfg.output.save_models:
        for model_key, model in models.items():
            path = cfg.output.models_dir / f"{model_key}.joblib"
            joblib.dump(
                {
                    "pipeline": model.pipeline,
                    "threshold": model.threshold,
                    "test_metrics": model.test_metrics.to_dict(),
                },
                path,
            )
            logger.info("Persisted %s -> %s", model_key, path)

    manifest = _environment_manifest(cfg, profile)
    manifest["results"] = report.results_frame.to_dict(orient="records")
    manifest_path = cfg.output.reports_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    tables["manifest"] = manifest_path

    logger.info("=" * 78)
    logger.info("Run complete. Artefacts in %s", cfg.output.root)
    logger.info("=" * 78)

    return PipelineArtifacts(
        profile=profile,
        models=models,
        report=report,
        figures={name: path for name, path in figures.items() if path is not None},
        tables=tables,
        manifest=manifest,
    )


__all__ = ["PipelineArtifacts", "run_analysis_phase", "run_ablations", "run_experiment"]
