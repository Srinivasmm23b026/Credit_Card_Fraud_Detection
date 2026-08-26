"""Typed, serialisable configuration for the fraud-detection experiment.

Every knob that changes a number in the final report lives here. The
:class:`ExperimentConfig` is dumped verbatim into the run manifest, so any
result in ``artifacts/`` can be traced back to the exact settings that produced
it.

Design note
-----------
Configuration objects are frozen dataclasses rather than dictionaries. A typo in
a dictionary key is a silent no-op that quietly invalidates a benchmark; a typo
in a dataclass field is a :class:`TypeError` at construction time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
"""Repository root, resolved from this file's location (import-location safe)."""

OutlierMethod = Literal["isolation_forest", "elliptic_envelope", "none"]
ReductionMethod = Literal["pca", "svd", "none"]
SplitStrategy = Literal["stratified", "temporal"]
ThresholdObjective = Literal["f1", "cost", "fixed"]


@dataclass(frozen=True)
class DataConfig:
    """Location and schema contract of the raw dataset.

    Attributes:
        csv_path: Path to ``creditcard.csv`` (MLG-ULB, 284,807 x 31).
        target: Name of the binary target column.
        time_column: Seconds elapsed since the first transaction in the file.
        amount_column: Transaction amount, used for cost-weighted metrics.
        drop_duplicates: Drop exact duplicate rows. The public file contains
            1,081 of them; leaving them in lets an identical transaction sit on
            both sides of the train/test split, which inflates test scores.
        n_expected_features: Number of anonymised PCA components (V1..V28).
    """

    csv_path: Path = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
    target: str = "Class"
    time_column: str = "Time"
    amount_column: str = "Amount"
    drop_duplicates: bool = True
    n_expected_features: int = 28


@dataclass(frozen=True)
class SplitConfig:
    """Train/test partitioning strategy.

    Attributes:
        strategy: ``"stratified"`` preserves the fraud rate in both partitions
            (the standard benchmark protocol). ``"temporal"`` holds out the last
            ``test_size`` fraction of the time axis, which mirrors production
            deployment, where a model is always scoring the future.
        test_size: Fraction of rows held out and never seen during fitting,
            outlier removal, reduction, or threshold selection.
        random_state: Seed for the stratified shuffle.
    """

    strategy: SplitStrategy = "stratified"
    test_size: float = 0.2
    random_state: int = 42


@dataclass(frozen=True)
class OutlierConfig:
    """Majority-class outlier suppression.

    Attributes:
        method: Detector family. ``isolation_forest`` scales linearly and makes
            no distributional assumption; ``elliptic_envelope`` assumes a single
            Gaussian mode and is fitted on a subsample for tractability.
        contamination: Expected fraction of the *majority* class to discard.
            The default is deliberately **two orders of magnitude below the
            conventional 0.01**. A contamination sweep on this dataset
            (``artifacts/reports/contamination_sweep_xgboost.csv``) shows
            out-of-fold PR-AUC degrading monotonically past ~0.0005: filtering
            the majority class removes *hard negatives* — the legitimate
            transactions closest to the fraud boundary — which are precisely the
            examples a discriminative model needs. At 0.01 the champion loses
            ~0.10 PR-AUC. See :mod:`fraud_detection.preprocessing.outliers`.
        fit_on: Which rows the detector is fitted on. ``"majority"`` is the only
            defensible setting on imbalanced fraud data — see
            :mod:`fraud_detection.preprocessing.outliers` for the rationale.
        max_fit_samples: Subsample cap for the O(n^2)-ish covariance estimator.
        random_state: Seed for the detector.
        enabled: Master switch, used by the ablation study.
    """

    method: OutlierMethod = "isolation_forest"
    contamination: float = 0.0005
    fit_on: Literal["majority", "all"] = "majority"
    max_fit_samples: int = 40_000
    random_state: int = 42
    enabled: bool = True


@dataclass(frozen=True)
class ReductionConfig:
    """Linear dimensionality reduction applied inside the model pipeline.

    Note:
        The default is ``"none"``, which is a **measured** decision, not an
        omission. ``V1..V28`` are already published principal components, so a
        second PCA is a pure rotation of an orthogonal basis: it leaves the
        linear model roughly unchanged (rotation-invariant up to the L2
        penalty, and mildly helpful here) but costs axis-aligned tree splits,
        which are *not* rotation-invariant. The ablation grid quantifies both
        effects each run. Pass ``--reduction pca`` to restore it; the PCA/SVD
        spectrum analysis runs every time regardless of this setting.

    Attributes:
        method: ``"pca"`` (mean-centred eigendecomposition of the covariance),
            ``"svd"`` (Truncated SVD, no centring), or ``"none"``.
        n_components: An ``int`` selects a fixed rank. A ``float`` in (0, 1) is
            only valid for PCA and selects the smallest rank explaining that
            fraction of variance. Truncated SVD requires an ``int``.
        whiten: Rescale components to unit variance (PCA only).
        random_state: Seed for the randomised solver.
    """

    method: ReductionMethod = "none"
    n_components: int | float = 0.95
    whiten: bool = False
    random_state: int = 42


@dataclass(frozen=True)
class TSNEConfig:
    """t-SNE embedding used strictly for visual diagnosis, never for modelling.

    Attributes:
        n_components: 2 or 3. Barnes-Hut supports both.
        perplexity: Effective number of neighbours; the local/global dial.
        learning_rate: ``"auto"`` resolves to ``max(N / early_exaggeration / 4, 50)``.
        n_iter: Optimisation steps.
        init: ``"pca"`` initialisation makes runs comparable and preserves some
            global structure that random init destroys.
        pca_preprocess_components: t-SNE is run on this many PCA components
            rather than raw features — the standard van der Maaten recipe for
            suppressing noise dimensions before the neighbour graph is built.
        n_majority_samples: Legitimate transactions sampled into the embedding.
            All frauds are always kept.
        random_state: Seed.
    """

    n_components: int = 2
    perplexity: float = 30.0
    learning_rate: float | Literal["auto"] = "auto"
    n_iter: int = 1_000
    init: Literal["pca", "random"] = "pca"
    pca_preprocess_components: int = 20
    n_majority_samples: int = 5_000
    random_state: int = 42


@dataclass(frozen=True)
class CVConfig:
    """Cross-validation protocol.

    Attributes:
        n_splits: Folds. With 492 positives, 5 folds leaves ~98 positives per
            validation fold — enough for a stable PR curve, few enough that
            10 folds would start producing noisy per-fold precision.
        shuffle: Shuffle before splitting.
        random_state: Seed.
        scoring: Fold-level ranking metric. Average precision (PR-AUC) is the
            only headline metric that does not flatter a model on a 1:577 split.
    """

    n_splits: int = 5
    shuffle: bool = True
    random_state: int = 42
    scoring: str = "average_precision"


@dataclass(frozen=True)
class CostConfig:
    """Business cost model used to turn probabilities into decisions.

    Attributes:
        cost_per_false_positive: Cost of blocking a legitimate transaction
            (review handling + customer friction), in currency units.
        false_negative_cost_is_amount: If ``True``, a missed fraud costs the
            transaction amount. If ``False``, ``cost_per_false_negative`` is used.
        cost_per_false_negative: Flat missed-fraud cost when the above is False.
    """

    cost_per_false_positive: float = 5.0
    false_negative_cost_is_amount: bool = True
    cost_per_false_negative: float = 150.0


@dataclass(frozen=True)
class ThresholdConfig:
    """Decision-threshold selection policy.

    Attributes:
        objective: ``"f1"`` maximises out-of-fold F1, ``"cost"`` minimises
            expected business cost, ``"fixed"`` uses ``fixed_value``.
        fixed_value: Threshold used when ``objective == "fixed"``.

    Note:
        The threshold is *always* selected on out-of-fold training predictions
        and then frozen before touching the test set. Selecting a threshold on
        the test set is the single most common way published fraud benchmarks
        overstate themselves.
    """

    objective: ThresholdObjective = "f1"
    fixed_value: float = 0.5


@dataclass(frozen=True)
class OutputConfig:
    """Where run artefacts are written.

    Attributes:
        root: Base artefacts directory.
        figures_dirname: Subdirectory for figures.
        models_dirname: Subdirectory for serialised estimators.
        reports_dirname: Subdirectory for JSON/CSV reports.
        dpi: Raster resolution for saved figures.
        save_models: Persist fitted estimators with joblib.
    """

    root: Path = PROJECT_ROOT / "artifacts"
    figures_dirname: str = "figures"
    models_dirname: str = "models"
    reports_dirname: str = "reports"
    dpi: int = 200
    save_models: bool = True

    @property
    def figures_dir(self) -> Path:
        """Absolute path to the figures directory."""
        return self.root / self.figures_dirname

    @property
    def models_dir(self) -> Path:
        """Absolute path to the models directory."""
        return self.root / self.models_dirname

    @property
    def reports_dir(self) -> Path:
        """Absolute path to the reports directory."""
        return self.root / self.reports_dirname

    def ensure_dirs(self) -> None:
        """Create all output directories if they do not yet exist."""
        for path in (self.figures_dir, self.models_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration composing every phase.

    Attributes:
        data: Ingestion settings.
        split: Train/test partitioning.
        outliers: Majority-class outlier suppression.
        reduction: Linear dimensionality reduction.
        tsne: Visualisation embedding.
        cv: Cross-validation protocol.
        cost: Business cost model.
        threshold: Decision-threshold policy.
        output: Artefact locations.
        baseline_models: Model keys treated as traditional baselines.
        champion_model: Model key treated as the champion.
        run_tsne: Whether to compute the (slow) t-SNE embedding.
        run_ablations: Whether to run the outlier/reduction ablation grid.
        random_state: Global seed echoed into the manifest.
    """

    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    outliers: OutlierConfig = field(default_factory=OutlierConfig)
    reduction: ReductionConfig = field(default_factory=ReductionConfig)
    tsne: TSNEConfig = field(default_factory=TSNEConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    baseline_models: tuple[str, ...] = ("logistic_regression", "random_forest")
    champion_model: str = "xgboost"
    run_tsne: bool = True
    run_ablations: bool = True
    random_state: int = 42

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the configuration.

        Returns:
            Nested dictionary with :class:`~pathlib.Path` values stringified.
        """

        def _coerce(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {k: _coerce(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_coerce(v) for v in value]
            return value

        return {k: _coerce(v) for k, v in asdict(self).items()}

    def save(self, path: Path) -> None:
        """Write the configuration to disk as indented JSON.

        Args:
            path: Destination file. Parent directories are created as needed.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


__all__ = [
    "PROJECT_ROOT",
    "CVConfig",
    "CostConfig",
    "DataConfig",
    "ExperimentConfig",
    "OutlierConfig",
    "OutputConfig",
    "ReductionConfig",
    "SplitConfig",
    "TSNEConfig",
    "ThresholdConfig",
]
