"""Imbalance-appropriate metrics, figures, and the benchmark report."""

from __future__ import annotations

from fraud_detection.evaluation.benchmark import (
    BenchmarkReport,
    LiftResult,
    build_benchmark_report,
    compute_lift,
    render_markdown_report,
)
from fraud_detection.evaluation.metrics import (
    ClassificationMetrics,
    compute_metrics,
    expected_cost,
    paired_bootstrap_lift,
    relative_lift,
    select_threshold,
)
from fraud_detection.evaluation.plots import (
    plot_confusion_matrices,
    plot_metric_comparison,
    plot_precision_recall_curves,
    plot_threshold_sweep,
)

__all__ = [
    "BenchmarkReport",
    "ClassificationMetrics",
    "LiftResult",
    "build_benchmark_report",
    "compute_lift",
    "compute_metrics",
    "expected_cost",
    "paired_bootstrap_lift",
    "plot_confusion_matrices",
    "plot_metric_comparison",
    "plot_precision_recall_curves",
    "plot_threshold_sweep",
    "relative_lift",
    "render_markdown_report",
    "select_threshold",
]
