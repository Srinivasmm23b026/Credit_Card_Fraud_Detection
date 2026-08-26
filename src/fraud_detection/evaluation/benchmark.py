"""Phase 5c - Benchmark assembly and the uplift report.

How the "10 % lift" claim is handled
====================================
A performance target is a hypothesis, not a result. This module therefore
**measures** the relative lift and reports it against the target rather than
asserting it. Three comparisons are produced for every metric:

``vs Logistic Regression``
    The linear baseline. The largest and least interesting gap: it mostly
    measures how non-linear the decision boundary is.
``vs Random Forest``
    The honest comparison. Both are ensembles of axis-aligned trees on identical
    inputs, so the difference isolates *boosting versus bagging* rather than
    "trees versus a hyperplane".
``vs baseline mean``
    The headline figure quoted in the executive summary: the champion against
    the average of the traditional-baseline family it replaces.

Each is accompanied by a **paired stratified bootstrap** interval. With roughly
98 positives in the test partition, a point estimate alone cannot distinguish a
real improvement from fold noise; the interval and the win-rate can.

Why boosting earns the margin on this problem
---------------------------------------------
1. **Sequential fitting on the gradient.** A random forest fits every tree to
   the same target and averages; no tree knows what the others got wrong. Each
   boosting round instead fits a tree to the *gradient of the loss* under the
   current ensemble. Once the easy 99.8 % of transactions are classified
   confidently, their gradients collapse toward zero and the next tree's split
   search is dominated by exactly the rows still being misclassified - which,
   under a 1:577 imbalance, are almost entirely fraud and fraud-adjacent. Each
   round is effectively an adaptive re-weighting toward the hard minority
   region, without ever resampling the data.

2. **Second-order split gains.** XGBoost scores a candidate split with

   .. math::
       \\mathcal{L}_{\\text{split}} = \\frac{1}{2}\\left[
       \\frac{G_L^2}{H_L+\\lambda} + \\frac{G_R^2}{H_R+\\lambda}
       - \\frac{(G_L+G_R)^2}{H_L+H_R+\\lambda}\\right] - \\gamma

   using both the gradient sum :math:`G` and the Hessian sum :math:`H`. For
   logistic loss :math:`h_i = p_i(1-p_i)`, which is largest exactly where the
   model is uncertain. The denominator therefore acts as a per-node confidence
   weighting: a region containing a handful of genuinely ambiguous transactions
   is worth more than a region containing thousands of obviously legitimate
   ones. Gini or entropy impurity, as used by the forest, has no equivalent
   notion of *how uncertain* the model currently is - it sees only class counts,
   and with 577 negatives per positive those counts are overwhelmingly negative.

3. **``scale_pos_weight`` acts inside the objective.** The multiplier is applied
   to the gradient and Hessian of positive examples, so it changes which splits
   look profitable during tree construction. A forest's ``class_weight`` also
   reweights impurity, but it cannot compensate for bootstrap draws that happen
   to contain few positives, and each tree still optimises impurity rather than
   loss reduction.

4. **Sparsity-aware split finding.** XGBoost learns a *default direction* per
   node for missing or zero-valued entries and evaluates split gain only over
   present values. On this dataset - dense, PCA-transformed - that yields little.
   It is decisive on the feature sets a production system actually accumulates:
   one-hot merchant categories, device fingerprints, velocity counters that are
   zero for most cards. This is the main reason the architecture generalises
   beyond the benchmark, and it is stated here as a design rationale rather than
   as a claim about the measured margin on ``creditcard.csv``.

5. **Regularisation that a forest lacks.** ``lambda`` shrinks leaf weights,
   ``gamma`` requires a minimum gain before a split is kept, and column/row
   subsampling decorrelates rounds. With 492 positives, an unregularised deep
   tree can isolate individual training frauds; the leaf-weight penalty
   :math:`w^* = -G/(H+\\lambda)` shrinks exactly those low-Hessian leaves the
   hardest, which is what keeps precision from collapsing off the training set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from fraud_detection.config import ExperimentConfig
from fraud_detection.evaluation.metrics import (
    MetricName,
    paired_bootstrap_lift,
    relative_lift,
)
from fraud_detection.logging_utils import get_logger

if TYPE_CHECKING:  # Deferred: models.training imports this module's siblings.
    from fraud_detection.models.training import TrainedModel

logger = get_logger(__name__)

HEADLINE_METRICS: tuple[MetricName, ...] = ("precision", "recall", "f1")
"""The three metrics the uplift target is stated against."""

REPORTED_METRICS: tuple[str, ...] = (
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "mcc",
    "amount_recall",
)


@dataclass(frozen=True)
class LiftResult:
    """Relative improvement of the champion over one baseline, for one metric.

    Attributes:
        metric: Metric compared.
        baseline_key: Baseline model key, or ``"baseline_mean"``.
        baseline_value: Baseline metric value.
        champion_value: Champion metric value.
        lift_pct: Relative improvement in percent.
        ci_low: Lower bound of the bootstrap interval, if computed.
        ci_high: Upper bound of the bootstrap interval, if computed.
        win_rate: Fraction of bootstrap resamples the champion won.
        meets_target: Whether ``lift_pct`` reaches the configured target.
    """

    metric: str
    baseline_key: str
    baseline_value: float
    champion_value: float
    lift_pct: float
    ci_low: float | None = None
    ci_high: float | None = None
    win_rate: float | None = None
    meets_target: bool = False


@dataclass
class BenchmarkReport:
    """The complete benchmark outcome.

    Attributes:
        results_frame: One row per model with every reported metric.
        cv_frame: Per-fold cross-validation scores.
        lift_results: Every champion-versus-baseline comparison.
        champion_key: Champion model key.
        baseline_keys: Baseline model keys.
        target_lift_pct: The uplift target being tested.
        config: The experiment configuration that produced this run.
        extras: Free-form additional tables (ablations, diagnostics).
    """

    results_frame: pd.DataFrame
    cv_frame: pd.DataFrame
    lift_results: list[LiftResult]
    champion_key: str
    baseline_keys: tuple[str, ...]
    target_lift_pct: float
    config: ExperimentConfig
    extras: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def lift_frame(self) -> pd.DataFrame:
        """Return the lift results as a dataframe."""
        return pd.DataFrame([vars(result) for result in self.lift_results])

    def headline_frame(self, baseline_key: str = "baseline_mean") -> pd.DataFrame:
        """Return the headline metric lifts against one baseline.

        Args:
            baseline_key: Which comparison to extract.

        Returns:
            A dataframe with one row per headline metric.
        """
        frame = self.lift_frame
        subset = frame[
            (frame["baseline_key"] == baseline_key) & (frame["metric"].isin(HEADLINE_METRICS))
        ]
        return subset.reset_index(drop=True)

    def target_met(self, baseline_key: str = "baseline_mean") -> bool:
        """Whether every headline metric meets the target against a baseline.

        Args:
            baseline_key: Which comparison to test.

        Returns:
            ``True`` if all three headline metrics reach the target.
        """
        headline = self.headline_frame(baseline_key)
        return bool(len(headline)) and bool(headline["meets_target"].all())


def compute_lift(
    champion: TrainedModel,
    baseline: TrainedModel,
    y_true: np.ndarray,
    metrics: Sequence[str] = REPORTED_METRICS,
    target_pct: float = 10.0,
    n_bootstrap: int = 500,
    random_state: int = 42,
) -> list[LiftResult]:
    """Compare a champion against one baseline across metrics.

    Args:
        champion: The champion model.
        baseline: The baseline model.
        y_true: Test labels shared by both.
        metrics: Metric attribute names to compare.
        target_pct: Uplift target in percent.
        n_bootstrap: Bootstrap resamples; ``0`` disables interval estimation.
        random_state: Seed.

    Returns:
        One :class:`LiftResult` per metric.
    """
    results: list[LiftResult] = []
    bootstrappable = {"precision", "recall", "f1", "pr_auc", "roc_auc", "mcc"}

    for metric in metrics:
        champion_value = float(getattr(champion.test_metrics, metric))
        baseline_value = float(getattr(baseline.test_metrics, metric))
        lift = relative_lift(champion_value, baseline_value)

        ci_low = ci_high = win_rate = None
        if n_bootstrap and metric in bootstrappable:
            boot = paired_bootstrap_lift(
                y_true,
                champion.test_proba,
                baseline.test_proba,
                champion.threshold,
                baseline.threshold,
                metric=metric,  # type: ignore[arg-type]
                n_bootstrap=n_bootstrap,
                random_state=random_state,
            )
            ci_low, ci_high, win_rate = boot["ci_low"], boot["ci_high"], boot["win_rate"]

        results.append(
            LiftResult(
                metric=metric,
                baseline_key=baseline.model_key,
                baseline_value=baseline_value,
                champion_value=champion_value,
                lift_pct=lift,
                ci_low=ci_low,
                ci_high=ci_high,
                win_rate=win_rate,
                meets_target=bool(np.isfinite(lift) and lift >= target_pct),
            )
        )
    return results


def _baseline_mean_lifts(
    champion: TrainedModel,
    baselines: Sequence[TrainedModel],
    metrics: Sequence[str],
    target_pct: float,
) -> list[LiftResult]:
    """Compare the champion against the mean of the baseline family."""
    results: list[LiftResult] = []
    for metric in metrics:
        champion_value = float(getattr(champion.test_metrics, metric))
        baseline_values = [float(getattr(model.test_metrics, metric)) for model in baselines]
        mean_value = float(np.mean(baseline_values))
        lift = relative_lift(champion_value, mean_value)
        results.append(
            LiftResult(
                metric=metric,
                baseline_key="baseline_mean",
                baseline_value=mean_value,
                champion_value=champion_value,
                lift_pct=lift,
                meets_target=bool(np.isfinite(lift) and lift >= target_pct),
            )
        )
    return results


def build_benchmark_report(
    models: Sequence[TrainedModel],
    y_true: np.ndarray,
    config: ExperimentConfig | None = None,
    target_pct: float = 10.0,
    n_bootstrap: int = 500,
) -> BenchmarkReport:
    """Assemble the full benchmark from a set of trained models.

    Args:
        models: All trained models, including the champion.
        y_true: Test labels.
        config: Experiment configuration.
        target_pct: Uplift target in percent.
        n_bootstrap: Bootstrap resamples for the intervals.

    Returns:
        A populated :class:`BenchmarkReport`.

    Raises:
        ValueError: If the champion is missing or there are no baselines.
    """
    cfg = config or ExperimentConfig()
    by_key = {model.model_key: model for model in models}

    if cfg.champion_model not in by_key:
        raise ValueError(
            f"Champion {cfg.champion_model!r} not among trained models {sorted(by_key)}."
        )
    baselines = [by_key[key] for key in cfg.baseline_models if key in by_key]
    if not baselines:
        raise ValueError("No baseline models were trained; nothing to compare against.")
    champion = by_key[cfg.champion_model]

    results_frame = pd.DataFrame(
        [
            {
                "model": model.display_name,
                "key": model.model_key,
                "role": model.role,
                "threshold": model.threshold,
                **{name: float(getattr(model.test_metrics, name)) for name in REPORTED_METRICS},
                "true_positives": model.test_metrics.true_positives,
                "false_positives": model.test_metrics.false_positives,
                "false_negatives": model.test_metrics.false_negatives,
                "n_alerts": model.test_metrics.n_alerts,
                "alert_rate": model.test_metrics.alert_rate,
                "n_samples": model.test_metrics.n_samples,
                "expected_cost": model.test_metrics.expected_cost,
                "cv_pr_auc_mean": model.cv.mean_pr_auc,
                "cv_pr_auc_std": model.cv.std_pr_auc,
                "fit_seconds": model.final_fit_seconds,
            }
            for model in models
        ]
    )

    cv_frame = pd.DataFrame(
        [
            {
                "model": model.display_name,
                "key": model.model_key,
                "fold": fold,
                "pr_auc": score,
                "fit_seconds": model.cv.fold_fit_seconds[fold - 1],
                "outliers_removed": model.cv.n_outliers_removed[fold - 1],
            }
            for model in models
            for fold, score in enumerate(model.cv.fold_pr_auc, start=1)
        ]
    )

    lift_results: list[LiftResult] = []
    for baseline in baselines:
        lift_results.extend(
            compute_lift(
                champion,
                baseline,
                y_true,
                REPORTED_METRICS,
                target_pct,
                n_bootstrap,
                cfg.random_state,
            )
        )
    lift_results.extend(
        _baseline_mean_lifts(champion, baselines, REPORTED_METRICS, target_pct)
    )

    report = BenchmarkReport(
        results_frame=results_frame,
        cv_frame=cv_frame,
        lift_results=lift_results,
        champion_key=champion.model_key,
        baseline_keys=tuple(model.model_key for model in baselines),
        target_lift_pct=target_pct,
        config=cfg,
    )

    for baseline_key in (*report.baseline_keys, "baseline_mean"):
        headline = report.headline_frame(baseline_key)
        if headline.empty:
            continue
        logger.info(
            "Lift vs %-20s | %s | target %.0f%% %s",
            baseline_key,
            "  ".join(
                f"{row.metric}: {row.lift_pct:+.1f}%" for row in headline.itertuples()
            ),
            target_pct,
            "MET" if bool(headline["meets_target"].all()) else "not met on all three",
        )
    return report


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render the benchmark as a self-contained Markdown document.

    Args:
        report: The assembled benchmark.

    Returns:
        Markdown source, ready to write to disk.
    """
    frame = report.results_frame.copy()
    champion_row = frame[frame["key"] == report.champion_key].iloc[0]

    lines: list[str] = [
        "# Benchmark report — credit card fraud detection",
        "",
        f"Dataset: `{report.config.data.csv_path}`  ",
        f"Split: {report.config.split.strategy}, test fraction "
        f"{report.config.split.test_size:.0%}  ",
        f"Cross-validation: StratifiedKFold(n_splits={report.config.cv.n_splits})  ",
        f"Outlier filter: {report.config.outliers.method} "
        f"(contamination {report.config.outliers.contamination}, majority class only)  ",
        f"Reduction: {report.config.reduction.method} "
        f"(n_components={report.config.reduction.n_components})  ",
        f"Threshold objective: {report.config.threshold.objective} "
        "(selected on out-of-fold predictions, frozen before test scoring)",
        "",
        "## Test-partition results",
        "",
        _markdown_table(
            frame[
                [
                    "model",
                    "role",
                    "threshold",
                    "precision",
                    "recall",
                    "f1",
                    "pr_auc",
                    "mcc",
                    "true_positives",
                    "false_positives",
                    "false_negatives",
                ]
            ],
            float_format="{:.4f}",
        ),
        "",
        "## Cross-validation stability (out-of-fold PR-AUC)",
        "",
        _markdown_table(
            frame[["model", "cv_pr_auc_mean", "cv_pr_auc_std", "fit_seconds"]],
            float_format="{:.4f}",
        ),
        "",
        "## Relative lift of the champion",
        "",
        f"Target: **{report.target_lift_pct:.0f}%** relative improvement on precision, "
        "recall and F1.",
        "",
    ]

    for baseline_key in (*report.baseline_keys, "baseline_mean"):
        subset = report.lift_frame
        subset = subset[
            (subset["baseline_key"] == baseline_key)
            & (subset["metric"].isin(HEADLINE_METRICS + ("pr_auc",)))
        ]
        if subset.empty:
            continue
        verdict = "**target met on all three headline metrics**" if report.target_met(
            baseline_key
        ) else "target not met on every headline metric"
        lines += [
            f"### {report.champion_key} vs {baseline_key} — {verdict}",
            "",
            _markdown_table(
                subset[
                    [
                        "metric",
                        "baseline_value",
                        "champion_value",
                        "lift_pct",
                        "ci_low",
                        "ci_high",
                        "win_rate",
                    ]
                ],
                float_format="{:.4f}",
            ),
            "",
        ]

    lines += [
        "## Operating summary",
        "",
        f"- Champion: **{champion_row['model']}** at threshold "
        f"{champion_row['threshold']:.4f}",
        f"- Catches {int(champion_row['true_positives'])} of "
        f"{int(champion_row['true_positives'] + champion_row['false_negatives'])} test frauds "
        f"({champion_row['recall']:.1%} recall)",
        f"- Raises {int(champion_row['n_alerts'])} alerts across "
        f"{int(champion_row['n_samples']):,} test transactions "
        f"({champion_row['alert_rate']:.4%} alert rate), of which "
        f"{int(champion_row['false_positives'])} are false",
        f"- Recovers {champion_row['amount_recall']:.1%} of fraudulent transaction value",
        f"- Expected cost under the configured cost model: "
        f"{champion_row['expected_cost']:,.2f}",
        "",
        "Confidence intervals are 95% paired stratified bootstrap over the test "
        "partition; `win_rate` is the share of resamples in which the champion beat "
        "the baseline on that metric.",
        "",
    ]
    return "\n".join(lines)


def _markdown_table(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    """Render a dataframe as a GitHub-flavoured Markdown table.

    Args:
        frame: Table to render.
        float_format: Format string applied to float columns.

    Returns:
        Markdown table source.
    """
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda value: "—" if pd.isna(value) else float_format.format(value)
            )
        else:
            formatted[column] = formatted[column].astype(str)

    header = "| " + " | ".join(formatted.columns) + " |"
    divider = "| " + " | ".join("---" for _ in formatted.columns) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in formatted.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def save_report(report: BenchmarkReport, output_dir: Path) -> dict[str, Path]:
    """Write every benchmark artefact to disk.

    Args:
        report: The assembled benchmark.
        output_dir: Destination directory.

    Returns:
        Mapping of artefact name to the path written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    targets: dict[str, Any] = {
        "results": (output_dir / "benchmark_results.csv", report.results_frame),
        "cv": (output_dir / "cross_validation_folds.csv", report.cv_frame),
        "lift": (output_dir / "relative_lift.csv", report.lift_frame),
        **{
            f"extra_{name}": (output_dir / f"{name}.csv", table)
            for name, table in report.extras.items()
        },
    }
    for name, (path, table) in targets.items():
        table.to_csv(path, index=False)
        paths[name] = path

    markdown_path = output_dir / "benchmark_report.md"
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    paths["markdown"] = markdown_path

    logger.info("Wrote %d benchmark artefacts to %s", len(paths), output_dir)
    return paths


__all__ = [
    "HEADLINE_METRICS",
    "REPORTED_METRICS",
    "BenchmarkReport",
    "LiftResult",
    "build_benchmark_report",
    "compute_lift",
    "render_markdown_report",
    "save_report",
]
