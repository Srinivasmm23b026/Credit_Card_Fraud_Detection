#!/usr/bin/env python
"""Command-line entry point for the fraud-detection experiment.

Examples:
    Full reference run (all three models, t-SNE, ablations)::

        python scripts/run_pipeline.py

    Fast iteration - skip the slow analysis phases::

        python scripts/run_pipeline.py --no-tsne --no-ablations

    Reproduce the textbook configuration this project measured and rejected
    (PCA at 95 % retained variance, outlier contamination at the conventional
    1 %) — it costs the champion ~0.10 PR-AUC::

        python scripts/run_pipeline.py --reduction pca --n-components 0.95 --contamination 0.01

    Deployment-realistic evaluation (train on the past, score the future)::

        python scripts/run_pipeline.py --split temporal

    Optimise the operating point for money rather than F1::

        python scripts/run_pipeline.py --threshold-objective cost
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow `python scripts/run_pipeline.py` without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_detection.config import (  # noqa: E402
    CVConfig,
    CostConfig,
    DataConfig,
    ExperimentConfig,
    OutlierConfig,
    OutputConfig,
    ReductionConfig,
    SplitConfig,
    TSNEConfig,
    ThresholdConfig,
)
from fraud_detection.logging_utils import configure_logging  # noqa: E402
from fraud_detection.models.zoo import MODEL_REGISTRY  # noqa: E402
from fraud_detection.pipeline import run_experiment  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser.

    Returns:
        A configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    data = parser.add_argument_group("data")
    data.add_argument("--csv", type=Path, default=DataConfig().csv_path,
                      help="Path to creditcard.csv.")
    data.add_argument("--split", choices=("stratified", "temporal"), default="stratified",
                      help="Train/test partitioning strategy.")
    data.add_argument("--test-size", type=float, default=0.2,
                      help="Held-out fraction.")
    data.add_argument("--keep-duplicates", action="store_true",
                      help="Retain the 1,081 exact duplicate rows (not recommended).")

    prep = parser.add_argument_group("preprocessing")
    prep.add_argument("--outlier-method",
                      choices=("isolation_forest", "elliptic_envelope", "none"),
                      default="isolation_forest",
                      help="Majority-class outlier detector.")
    prep.add_argument("--contamination", type=float, default=OutlierConfig().contamination,
                      help="Fraction of majority-class rows to discard. The default is "
                           "two orders of magnitude below the conventional 0.01 — see the "
                           "contamination sweep in the README.")
    prep.add_argument("--reduction", choices=("pca", "svd", "none"),
                      default=ReductionConfig().method,
                      help="Dimensionality reduction inside the model pipeline. Defaults to "
                           "'none' because V1..V28 are already principal components; the "
                           "PCA/SVD spectrum analysis runs regardless of this flag.")
    prep.add_argument("--n-components", type=str, default="0.95",
                      help="Int rank, or a float variance fraction (PCA only).")

    modelling = parser.add_argument_group("modelling")
    modelling.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY),
                           choices=list(MODEL_REGISTRY),
                           help="Subset of models to train.")
    modelling.add_argument("--folds", type=int, default=5,
                           help="StratifiedKFold splits.")
    modelling.add_argument("--threshold-objective", choices=("f1", "cost", "fixed"),
                           default="f1", help="Decision-threshold policy.")
    modelling.add_argument("--fixed-threshold", type=float, default=0.5,
                           help="Threshold used when --threshold-objective=fixed.")
    modelling.add_argument("--target-lift", type=float, default=10.0,
                           help="Relative uplift target in percent.")
    modelling.add_argument("--bootstrap", type=int, default=500,
                           help="Paired bootstrap resamples (0 disables intervals).")
    modelling.add_argument("--seed", type=int, default=42, help="Global random seed.")

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--no-tsne", action="store_true", help="Skip the t-SNE phase.")
    runtime.add_argument("--no-ablations", action="store_true", help="Skip the ablation grid.")
    runtime.add_argument("--no-save-models", action="store_true",
                         help="Do not persist fitted pipelines.")
    runtime.add_argument("--tsne-majority-samples", type=int, default=5_000,
                         help="Legitimate rows sampled into the t-SNE embedding.")
    runtime.add_argument("--output", type=Path, default=OutputConfig().root,
                         help="Artefact directory.")
    runtime.add_argument("--verbose", action="store_true", help="DEBUG-level console logging.")
    return parser


def _parse_components(raw: str) -> int | float:
    """Interpret the --n-components argument.

    Args:
        raw: Raw string from the command line.

    Returns:
        An ``int`` rank or a ``float`` variance fraction.

    Raises:
        argparse.ArgumentTypeError: If the value is neither, or out of range.
    """
    try:
        if "." in raw:
            value = float(raw)
            if not 0.0 < value < 1.0:
                raise argparse.ArgumentTypeError(
                    f"A float --n-components is a variance fraction and must lie in (0, 1); "
                    f"got {value}."
                )
            return value
        rank = int(raw)
        if rank < 1:
            raise argparse.ArgumentTypeError(f"--n-components must be >= 1; got {rank}.")
        return rank
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Could not parse --n-components={raw!r}.") from exc


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    """Translate parsed arguments into an :class:`ExperimentConfig`.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The assembled configuration.
    """
    return ExperimentConfig(
        data=DataConfig(csv_path=args.csv, drop_duplicates=not args.keep_duplicates),
        split=SplitConfig(
            strategy=args.split, test_size=args.test_size, random_state=args.seed
        ),
        outliers=OutlierConfig(
            method=args.outlier_method,
            contamination=args.contamination,
            random_state=args.seed,
            enabled=args.outlier_method != "none",
        ),
        reduction=ReductionConfig(
            method=args.reduction,
            n_components=_parse_components(args.n_components),
            random_state=args.seed,
        ),
        tsne=TSNEConfig(
            n_majority_samples=args.tsne_majority_samples, random_state=args.seed
        ),
        cv=CVConfig(n_splits=args.folds, random_state=args.seed),
        cost=CostConfig(),
        threshold=ThresholdConfig(
            objective=args.threshold_objective, fixed_value=args.fixed_threshold
        ),
        output=OutputConfig(root=args.output, save_models=not args.no_save_models),
        run_tsne=not args.no_tsne,
        run_ablations=not args.no_ablations,
        random_state=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline from the command line.

    Args:
        argv: Argument vector; defaults to :data:`sys.argv`.

    Returns:
        Process exit code: 0 on success, 1 on a handled failure.
    """
    args = build_parser().parse_args(argv)
    configure_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        config = config_from_args(args)
        artifacts = run_experiment(
            config,
            model_keys=args.models,
            target_lift_pct=args.target_lift,
            n_bootstrap=args.bootstrap,
        )
    except FileNotFoundError as exc:
        print(f"\nDataset error:\n{exc}\n", file=sys.stderr)
        return 1
    except (ValueError, KeyError) as exc:
        print(f"\nConfiguration error: {exc}\n", file=sys.stderr)
        return 1

    frame = artifacts.report.results_frame
    print("\n" + "=" * 78)
    print("TEST-PARTITION RESULTS")
    print("=" * 78)
    print(
        frame[["model", "role", "threshold", "precision", "recall", "f1", "pr_auc"]]
        .to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    print("\n" + "=" * 78)
    print(f"RELATIVE LIFT OF {artifacts.report.champion_key.upper()} "
          f"(target {args.target_lift:.0f}%)")
    print("=" * 78)
    lift = artifacts.report.lift_frame
    headline = lift[lift["metric"].isin(("precision", "recall", "f1"))]
    print(
        headline[
            ["metric", "baseline_key", "baseline_value", "champion_value", "lift_pct",
             "ci_low", "ci_high", "win_rate", "meets_target"]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    print(f"\nArtefacts written to {config.output.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
