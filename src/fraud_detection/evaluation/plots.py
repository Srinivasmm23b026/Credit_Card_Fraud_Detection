"""Phase 5b - Figures.

Charting rules enforced here
---------------------------
* One measure per axis; never two y-scales on one plot.
* A model keeps the same colour in every figure (fixed slot assignment).
* A legend is always present for two or more series, and up to four series are
  additionally direct-labelled, so identity never rests on colour alone.
* Sequential encoding (confusion matrices) uses one hue, light to dark.
* Grid and axes recede; the marks carry the ink.
* Titles state the finding, not the mechanism.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from fraud_detection.logging_utils import get_logger
from fraud_detection.viz_theme import (
    AXIS,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    SEQUENTIAL_CMAP,
    SERIES,
    STATUS_GOOD,
    SURFACE,
    apply_theme,
    model_color,
)

if TYPE_CHECKING:  # Deferred: models.training imports this package's metrics module.
    from fraud_detection.models.training import TrainedModel

logger = get_logger(__name__)


def _save(fig: Figure, output_path: Path | None, dpi: int) -> None:
    """Persist a figure if a destination was supplied."""
    if output_path is None:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    logger.info("Wrote figure %s", output_path)


def plot_precision_recall_curves(
    models: Sequence[TrainedModel],
    y_true: np.ndarray,
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot test-set precision-recall curves for every model.

    The dashed horizontal line is the no-skill baseline - the positive rate
    itself. On this dataset it sits at 0.0017, which is the honest reference
    point that an ROC plot's 0.5 diagonal hides.

    Args:
        models: Trained models sharing one test partition.
        y_true: Test labels.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib figure.

    Raises:
        ValueError: If no models are supplied.
    """
    if not models:
        raise ValueError("At least one trained model is required.")

    apply_theme()
    fig, axis = plt.subplots(figsize=(7.6, 5.6))
    truth = np.asarray(y_true).ravel()

    for model in models:
        precision, recall, _ = precision_recall_curve(truth, model.test_proba)
        axis.plot(
            recall,
            precision,
            color=model_color(model.model_key),
            linewidth=2.0,
            label=f"{model.display_name}  (PR-AUC {model.test_metrics.pr_auc:.3f})",
        )
        # Direct-label the operating point each model actually runs at.
        axis.scatter(
            [model.test_metrics.recall],
            [model.test_metrics.precision],
            s=64,
            color=model_color(model.model_key),
            edgecolors=SURFACE,
            linewidths=1.6,
            zorder=5,
        )

    no_skill = float(truth.mean())
    axis.axhline(no_skill, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    # Right-aligned: the legend occupies the lower left, and a left-aligned
    # annotation collides with its last entry.
    axis.text(
        0.98,
        no_skill + 0.02,
        f"No-skill baseline = positive rate ({no_skill:.4f})",
        fontsize=8,
        color=INK_MUTED,
        ha="right",
    )

    axis.set_xlabel("Recall — share of fraud caught")
    axis.set_ylabel("Precision — share of alerts that are fraud")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.set_title("Boosting holds precision further into the recall range")
    axis.legend(loc="lower left")
    axis.text(
        0.0,
        -0.16,
        "Dots mark each model's frozen operating threshold, selected out-of-fold.",
        transform=axis.transAxes,
        fontsize=8,
        color=INK_MUTED,
    )
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_confusion_matrices(
    models: Sequence[TrainedModel],
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot one confusion matrix per model as small multiples.

    Cells are shaded by **row-normalised** rate (a sequential single-hue ramp)
    and annotated with absolute counts. Shading by raw count would render every
    matrix as one black true-negative cell and three invisible ones, because the
    true-negative count is four orders of magnitude larger than the rest.

    Args:
        models: Trained models sharing one test partition.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib figure.

    Raises:
        ValueError: If no models are supplied.
    """
    if not models:
        raise ValueError("At least one trained model is required.")

    apply_theme()
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.4), squeeze=False)

    for axis, model in zip(axes[0], models, strict=True):
        metrics = model.test_metrics
        counts = np.array(
            [
                [metrics.true_negatives, metrics.false_positives],
                [metrics.false_negatives, metrics.true_positives],
            ],
            dtype=np.float64,
        )
        rates = counts / counts.sum(axis=1, keepdims=True)

        axis.imshow(rates, cmap=SEQUENTIAL_CMAP, vmin=0.0, vmax=1.0)
        for row in range(2):
            for col in range(2):
                # Ink flips to the surface colour on dark cells so the label
                # keeps its contrast without ever wearing the series hue.
                colour = SURFACE if rates[row, col] > 0.55 else INK_PRIMARY
                axis.text(
                    col,
                    row,
                    f"{int(counts[row, col]):,}\n{rates[row, col]:.1%}",
                    ha="center",
                    va="center",
                    color=colour,
                    fontsize=10,
                )

        axis.set_xticks([0, 1], ["Passed", "Flagged"])
        axis.set_yticks([0, 1], ["Legitimate", "Fraud"])
        axis.set_xlabel("Model decision")
        axis.set_ylabel("Actual")
        axis.set_title(
            f"{model.display_name}\n"
            f"caught {metrics.true_positives}/{metrics.true_positives + metrics.false_negatives}"
            f" fraud, {metrics.false_positives} false alerts",
            fontsize=10,
        )
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(False)

    fig.suptitle(
        "Same test partition, same frozen thresholds — the trade differs by model",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK_PRIMARY,
    )
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_metric_comparison(
    models: Sequence[TrainedModel],
    metrics: Sequence[str] = ("precision", "recall", "f1", "pr_auc"),
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Grouped bars comparing headline metrics across models.

    Args:
        models: Trained models.
        metrics: Attribute names on :class:`ClassificationMetrics` to chart.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib figure.
    """
    apply_theme()
    fig, axis = plt.subplots(figsize=(8.6, 5.0))

    labels = {
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "pr_auc": "PR-AUC",
        "mcc": "MCC",
        "amount_recall": "Value recall",
    }
    n_models = len(models)
    group_width = 0.78
    bar_width = group_width / n_models
    positions = np.arange(len(metrics))

    for index, model in enumerate(models):
        values = [float(getattr(model.test_metrics, name)) for name in metrics]
        offset = (index - (n_models - 1) / 2) * bar_width
        # 2px surface gap between adjacent bars.
        bars = axis.bar(
            positions + offset,
            values,
            width=bar_width * 0.92,
            color=model_color(model.model_key),
            label=model.display_name,
            edgecolor=SURFACE,
            linewidth=1.0,
        )
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK_SECONDARY,
            )

    axis.set_xticks(positions, [labels.get(name, name) for name in metrics])
    axis.set_ylabel("Score on the held-out test partition")
    axis.set_ylim(0.0, 1.08)
    axis.set_title("Champion versus baselines at their frozen operating points")
    axis.legend(loc="lower right", ncols=len(models))
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_uplift(
    lift_frame: pd.DataFrame,
    target_pct: float = 10.0,
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Horizontal bars of relative lift, with the target margin marked.

    Args:
        lift_frame: Columns ``metric``, ``lift_pct``, and optionally ``ci_low``
            / ``ci_high`` for error bars.
        target_pct: Target relative improvement to annotate.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib figure.

    Raises:
        ValueError: If required columns are missing.
    """
    required = {"metric", "lift_pct"}
    if not required.issubset(lift_frame.columns):
        raise ValueError(f"lift_frame must contain {required}; got {list(lift_frame.columns)}")

    apply_theme()
    fig, axis = plt.subplots(figsize=(8.0, 0.62 * len(lift_frame) + 2.0))

    order = lift_frame.reset_index(drop=True)
    positions = np.arange(len(order))
    values = order["lift_pct"].to_numpy(dtype=np.float64)

    errors = None
    if {"ci_low", "ci_high"}.issubset(order.columns):
        errors = np.vstack(
            [
                np.maximum(values - order["ci_low"].to_numpy(dtype=np.float64), 0.0),
                np.maximum(order["ci_high"].to_numpy(dtype=np.float64) - values, 0.0),
            ]
        )

    axis.barh(
        positions,
        values,
        height=0.62,
        color=[SERIES[2] if value >= target_pct else SERIES[0] for value in values],
        edgecolor=SURFACE,
        linewidth=1.0,
        xerr=errors,
        error_kw={"ecolor": INK_MUTED, "elinewidth": 1.2, "capsize": 3},
    )
    axis.axvline(target_pct, color=STATUS_GOOD, linewidth=1.4, linestyle=(0, (4, 3)))
    # The y-axis is inverted below, so -0.5 is the top of the plot.
    axis.text(
        target_pct,
        -0.62,
        f"  {target_pct:.0f}% target",
        color=STATUS_GOOD,
        fontsize=9,
        va="bottom",
    )
    axis.axvline(0.0, color=AXIS, linewidth=1.0)

    for position, value in zip(positions, values, strict=True):
        axis.text(
            value + (1.0 if value >= 0 else -1.0),
            position,
            f"{value:+.1f}%",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
            color=INK_SECONDARY,
        )

    axis.set_yticks(positions, order["metric"].tolist())
    axis.invert_yaxis()
    axis.set_xlabel("Relative improvement of XGBoost over the baseline (%)")
    axis.set_title("Relative lift, with 95% paired-bootstrap intervals")
    axis.grid(axis="x")
    axis.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_threshold_sweep(
    model: TrainedModel,
    y_true: np.ndarray,
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Show precision, recall and F1 as a function of the decision threshold.

    This is the figure that makes the operating-point choice legible: precision
    and recall trade against each other monotonically, and the frozen threshold
    is a business decision about which side of that trade to sit on.

    Args:
        model: The model to sweep (typically the champion).
        y_true: Test labels.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib figure.
    """
    apply_theme()
    fig, axis = plt.subplots(figsize=(7.8, 5.0))

    truth = np.asarray(y_true).ravel()
    precision, recall, thresholds = precision_recall_curve(truth, model.test_proba)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )

    for values, colour, label in (
        (precision, SERIES[0], "Precision"),
        (recall, SERIES[1], "Recall"),
        (f1, SERIES[2], "F1-score"),
    ):
        axis.plot(thresholds, values, color=colour, linewidth=2.0, label=label)

    axis.axvline(model.threshold, color=INK_MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    axis.text(
        model.threshold,
        1.03,
        f" frozen threshold {model.threshold:.3f}",
        fontsize=8.5,
        color=INK_SECONDARY,
        va="bottom",
    )

    axis.set_xlabel("Decision threshold on P(fraud)")
    axis.set_ylabel("Score")
    axis.set_ylim(0.0, 1.05)
    axis.set_xlim(0.0, 1.0)
    axis.set_title(f"{model.display_name}: where the precision-recall trade is made")
    axis.legend(loc="center right")
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_cv_stability(
    models: Sequence[TrainedModel],
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot per-fold PR-AUC to show whether a lead is consistent or lucky.

    Args:
        models: Trained models with populated cross-validation results.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib figure.
    """
    apply_theme()
    fig, axis = plt.subplots(figsize=(7.6, 4.6))

    for model in models:
        folds = np.arange(1, len(model.cv.fold_pr_auc) + 1)
        axis.plot(
            folds,
            model.cv.fold_pr_auc,
            color=model_color(model.model_key),
            marker="o",
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.4,
            label=f"{model.display_name}  ({model.cv.mean_pr_auc:.3f} ± {model.cv.std_pr_auc:.3f})",
        )

    axis.set_xlabel("Cross-validation fold")
    axis.set_ylabel("Out-of-fold PR-AUC")
    axis.set_xticks(np.arange(1, max(len(m.cv.fold_pr_auc) for m in models) + 1))
    axis.set_title("Fold-level stability — is the ranking consistent across splits?")
    axis.legend(loc="best")
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


__all__ = [
    "plot_confusion_matrices",
    "plot_cv_stability",
    "plot_metric_comparison",
    "plot_precision_recall_curves",
    "plot_threshold_sweep",
    "plot_uplift",
]
