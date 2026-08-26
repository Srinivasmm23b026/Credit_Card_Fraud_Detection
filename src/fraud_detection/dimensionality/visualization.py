r"""Phase 3b - t-SNE: visualising class separation.

PCA captures global variance; t-SNE preserves local neighbourhoods
==================================================================

**PCA is a linear map with a global, second-order objective.** It finds the
orthogonal basis :math:`W` maximising :math:`\mathrm{tr}(W^\top \Sigma W)`.
Every point contributes to a single covariance matrix, so PCA answers one
question: *along which straight lines does the whole cloud spread the most?* It
is a rotation, so it preserves the global geometry - relative distances,
directions and the position of the origin all remain interpretable, and any new
point can be projected with the same matrix multiply. What it cannot do is bend:
if the classes are separated by a curved boundary, no linear projection will
show them apart.

**t-SNE is a non-linear embedding with a local, probabilistic objective.** It
converts distances to neighbour probabilities. In the original space it uses a
Gaussian kernel per point,

.. math::
    p_{j|i} = \frac{\exp(-\|x_i-x_j\|^2 / 2\sigma_i^2)}
                   {\sum_{k \neq i}\exp(-\|x_i-x_k\|^2 / 2\sigma_i^2)}

with the bandwidth :math:`\sigma_i` solved per point so that the perplexity
:math:`2^{H(P_i)}` matches the configured value - i.e. every point gets roughly
the same *effective number of neighbours*, whether it sits in a dense or sparse
region. In the embedding it uses a Student-t kernel with one degree of freedom,

.. math::
    q_{ij} = \frac{(1+\|y_i-y_j\|^2)^{-1}}{\sum_{k \neq l}(1+\|y_k-y_l\|^2)^{-1}}

and minimises :math:`\mathrm{KL}(P\|Q) = \sum_{ij} p_{ij}\log(p_{ij}/q_{ij})`.

Three consequences follow directly from those formulas, and they are why the
plots must be read carefully:

1. **The KL divergence is asymmetric.** A large :math:`p_{ij}` paired with a
   small :math:`q_{ij}` incurs a large penalty (true neighbours pushed apart);
   the reverse costs almost nothing (distant points placed nearby). The
   optimiser therefore protects local neighbourhoods and spends global structure
   freely. **Distances *between* clusters carry no reliable meaning.**
2. **The heavy-tailed Student-t kernel fixes the crowding problem.** The volume
   available at radius :math:`r` grows as :math:`r^{d}`; compressing 30
   dimensions into 2 leaves nowhere to put the moderately-distant points. The
   heavy tail lets a moderate high-dimensional distance map to a much larger
   embedded distance, so clusters get room to separate. A side effect is that
   **cluster size and density in the plot are artefacts**, not measurements.
3. **The map is non-parametric.** The embedding coordinates are free parameters
   optimised for these specific points; there is no learned function to apply to
   a new transaction. That is why scikit-learn's ``TSNE`` exposes
   ``fit_transform`` but no ``transform``, and why t-SNE appears **only** in the
   visualisation layer of this project and never in a model pipeline. Using it
   as a feature extractor would be a leakage bug and an inference dead end.

Practical protocol used here
----------------------------
* Run t-SNE on the top ~20 **PCA** components rather than raw features. This is
  the standard van der Maaten recipe: it suppresses noise directions, makes the
  neighbour graph cheaper, and stabilises the result.
* Subsample the majority class but **keep every fraud row**, so the rare class is
  visible at all. The plotted class ratio is deliberately not the population
  ratio, and the axis label says so.
* Fix ``random_state`` and use PCA initialisation, so successive runs are
  comparable rather than merely similar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from fraud_detection.config import TSNEConfig
from fraud_detection.logging_utils import get_logger, timed
from fraud_detection.viz_theme import (
    CLASS_COLORS,
    CLASS_LABELS,
    INK_MUTED,
    INK_SECONDARY,
    SURFACE,
    apply_theme,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class TSNEEmbedding:
    """A computed low-dimensional embedding and its provenance.

    Attributes:
        coordinates: Array of shape ``(n_samples, n_components)``.
        labels: Class labels aligned to ``coordinates``.
        method: ``"t-SNE"`` or ``"PCA"``.
        kl_divergence: Final KL objective (t-SNE only; ``None`` for PCA).
        params: The settings that produced the embedding, for the figure caption.
    """

    coordinates: np.ndarray
    labels: np.ndarray
    method: str
    kl_divergence: float | None = None
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def n_components(self) -> int:
        """Dimensionality of the embedding."""
        return int(self.coordinates.shape[1])


def stratified_subsample(
    features: np.ndarray,
    target: np.ndarray,
    n_majority: int = 5_000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample the majority class while keeping every minority row.

    t-SNE is :math:`O(n \\log n)` with Barnes-Hut but still impractical at
    284,807 points, and - more importantly - at the true 1:577 ratio the fraud
    class would be invisible under the legitimate cloud.

    Args:
        features: Scaled design matrix.
        target: Binary labels aligned to ``features``.
        n_majority: Number of legitimate rows to retain.
        random_state: Seed for the sampler.

    Returns:
        ``(X_subset, y_subset)``, row order shuffled so plotting order does not
        systematically hide one class behind the other.

    Raises:
        ValueError: On length mismatch or a non-positive sample size.
    """
    matrix = np.asarray(features, dtype=np.float64)
    labels = np.asarray(target).ravel()
    if len(matrix) != len(labels):
        raise ValueError(f"Length mismatch: X has {len(matrix)}, y has {len(labels)}.")
    if n_majority <= 0:
        raise ValueError(f"n_majority must be positive, got {n_majority}.")

    rng = np.random.default_rng(random_state)
    minority_idx = np.flatnonzero(labels == 1)
    majority_idx = np.flatnonzero(labels == 0)
    take = min(n_majority, majority_idx.size)
    sampled_majority = rng.choice(majority_idx, size=take, replace=False)

    keep = np.concatenate([minority_idx, sampled_majority])
    rng.shuffle(keep)
    logger.info(
        "t-SNE subsample: %d fraud + %d legitimate = %d points (plot ratio 1:%.0f, "
        "population ratio 1:%.0f)",
        minority_idx.size,
        take,
        keep.size,
        take / max(minority_idx.size, 1),
        majority_idx.size / max(minority_idx.size, 1),
    )
    return matrix[keep], labels[keep]


def compute_tsne_embedding(
    features: np.ndarray,
    target: np.ndarray,
    config: TSNEConfig | None = None,
) -> TSNEEmbedding:
    """Run PCA-then-t-SNE on a subsample and return the embedding.

    Args:
        features: Scaled design matrix (already standardised).
        target: Binary labels aligned to ``features``.
        config: t-SNE settings.

    Returns:
        The computed :class:`TSNEEmbedding`.

    Raises:
        ValueError: If ``n_components`` is not 2 or 3, or perplexity is not
            strictly less than the number of subsampled points.
    """
    cfg = config or TSNEConfig()
    if cfg.n_components not in (2, 3):
        raise ValueError(f"t-SNE here supports 2 or 3 components, got {cfg.n_components}.")

    subset_x, subset_y = stratified_subsample(
        features, target, cfg.n_majority_samples, cfg.random_state
    )
    if cfg.perplexity >= len(subset_x):
        raise ValueError(
            f"perplexity ({cfg.perplexity}) must be < n_samples ({len(subset_x)})."
        )

    n_pca = min(cfg.pca_preprocess_components, subset_x.shape[1])
    pre = PCA(n_components=n_pca, random_state=cfg.random_state)
    dense = pre.fit_transform(subset_x)
    logger.info(
        "t-SNE pre-reduction: %d -> %d PCA components (%.1f%% variance retained)",
        subset_x.shape[1],
        n_pca,
        100 * pre.explained_variance_ratio_.sum(),
    )

    tsne = TSNE(
        n_components=cfg.n_components,
        perplexity=cfg.perplexity,
        learning_rate=cfg.learning_rate,
        max_iter=cfg.n_iter,
        init=cfg.init,
        random_state=cfg.random_state,
        method="barnes_hut",
        verbose=0,
    )
    with timed(f"t-SNE {cfg.n_components}-D on {len(dense):,} points", logger):
        coordinates = tsne.fit_transform(dense)

    logger.info("t-SNE converged with KL divergence %.4f", float(tsne.kl_divergence_))
    return TSNEEmbedding(
        coordinates=coordinates,
        labels=subset_y,
        method="t-SNE",
        kl_divergence=float(tsne.kl_divergence_),
        params={
            "perplexity": cfg.perplexity,
            "max_iter": cfg.n_iter,
            "init": cfg.init,
            "pca_components": n_pca,
            "n_points": int(len(dense)),
        },
    )


def compute_pca_embedding(
    features: np.ndarray,
    target: np.ndarray,
    config: TSNEConfig | None = None,
) -> TSNEEmbedding:
    """Project the same subsample with PCA, for a like-for-like comparison.

    Args:
        features: Scaled design matrix.
        target: Binary labels aligned to ``features``.
        config: Reuses the t-SNE settings so both embeddings see identical rows.

    Returns:
        A 2-D PCA :class:`TSNEEmbedding`.
    """
    cfg = config or TSNEConfig()
    subset_x, subset_y = stratified_subsample(
        features, target, cfg.n_majority_samples, cfg.random_state
    )
    pca = PCA(n_components=2, random_state=cfg.random_state)
    coordinates = pca.fit_transform(subset_x)
    return TSNEEmbedding(
        coordinates=coordinates,
        labels=subset_y,
        method="PCA",
        params={
            "explained_variance": float(pca.explained_variance_ratio_.sum()),
            "n_points": int(len(subset_x)),
        },
    )


def _scatter_classes(axis: plt.Axes, embedding: TSNEEmbedding, marker_size: float = 12.0) -> None:
    """Draw the two classes with the fixed class palette.

    The majority class is drawn first and translucent; the rare class is drawn
    on top with a surface-coloured ring so individual fraud points stay legible
    where they overlap the legitimate cloud.
    """
    coords, labels = embedding.coordinates, embedding.labels
    axis.scatter(
        coords[labels == 0, 0],
        coords[labels == 0, 1],
        s=marker_size,
        c=CLASS_COLORS[0],
        alpha=0.35,
        linewidths=0,
        rasterized=True,
        label=CLASS_LABELS[0],
    )
    axis.scatter(
        coords[labels == 1, 0],
        coords[labels == 1, 1],
        s=marker_size * 2.2,
        c=CLASS_COLORS[1],
        alpha=0.95,
        edgecolors=SURFACE,
        linewidths=1.0,
        label=CLASS_LABELS[1],
    )


def _style_embedding_axes(axis: plt.Axes, method: str) -> None:
    """Strip the tick values from an embedding plot.

    Embedding coordinates are arbitrary up to rotation (PCA) or have no
    metric meaning at all (t-SNE), so numeric ticks would invite exactly the
    over-reading the module docstring warns about.
    """
    axis.set_xlabel(f"{method} dimension 1", color=INK_SECONDARY)
    axis.set_ylabel(f"{method} dimension 2", color=INK_SECONDARY)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_visible(True)


def plot_tsne_2d(
    embedding: TSNEEmbedding,
    output_path: Path | None = None,
    dpi: int = 200,
    title: str = "Fraud separates into compact islands under t-SNE",
) -> Figure:
    """Plot a 2-D embedding coloured by class.

    Args:
        embedding: A 2-D embedding.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution for the saved file.
        title: Figure title. Write the finding, not the mechanism.

    Returns:
        The matplotlib :class:`~matplotlib.figure.Figure`.

    Raises:
        ValueError: If the embedding is not 2-D.
    """
    if embedding.n_components != 2:
        raise ValueError(f"Expected a 2-D embedding, got {embedding.n_components}-D.")

    apply_theme()
    fig, axis = plt.subplots(figsize=(7.2, 6.0))
    _scatter_classes(axis, embedding)
    _style_embedding_axes(axis, embedding.method)

    axis.set_title(title)
    n_fraud = int((embedding.labels == 1).sum())
    n_legit = int((embedding.labels == 0).sum())
    caption = (
        f"{n_fraud} fraud vs {n_legit:,} legitimate (majority subsampled for legibility). "
    )
    if embedding.kl_divergence is not None:
        caption += (
            f"perplexity {embedding.params.get('perplexity')}, "
            f"KL {embedding.kl_divergence:.2f}. "
            "Cluster sizes and between-cluster distances are not meaningful."
        )
    axis.text(
        0.0,
        -0.09,
        caption,
        transform=axis.transAxes,
        fontsize=8,
        color=INK_MUTED,
        va="top",
    )
    axis.legend(loc="best", markerscale=1.6)
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_tsne_3d(
    embedding: TSNEEmbedding,
    output_path: Path | None = None,
    dpi: int = 200,
    title: str = "The same separation viewed in three t-SNE dimensions",
) -> Figure:
    """Plot a 3-D embedding coloured by class.

    Args:
        embedding: A 3-D embedding.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution for the saved file.
        title: Figure title.

    Returns:
        The matplotlib :class:`~matplotlib.figure.Figure`.

    Raises:
        ValueError: If the embedding is not 3-D.
    """
    if embedding.n_components != 3:
        raise ValueError(f"Expected a 3-D embedding, got {embedding.n_components}-D.")

    apply_theme()
    fig = plt.figure(figsize=(7.6, 6.4))
    axis = fig.add_subplot(projection="3d")
    coords, labels = embedding.coordinates, embedding.labels

    axis.scatter(
        *coords[labels == 0].T,
        s=8,
        c=CLASS_COLORS[0],
        alpha=0.25,
        linewidths=0,
        label=CLASS_LABELS[0],
        depthshade=False,
    )
    axis.scatter(
        *coords[labels == 1].T,
        s=26,
        c=CLASS_COLORS[1],
        alpha=0.95,
        edgecolors=SURFACE,
        linewidths=0.8,
        label=CLASS_LABELS[1],
        depthshade=False,
    )

    for setter, label in (
        (axis.set_xlabel, "t-SNE 1"),
        (axis.set_ylabel, "t-SNE 2"),
        (axis.set_zlabel, "t-SNE 3"),
    ):
        setter(label, color=INK_SECONDARY, fontsize=9)
    for setter in (axis.set_xticks, axis.set_yticks, axis.set_zticks):
        setter([])

    axis.set_title(title)
    axis.legend(loc="upper left", markerscale=1.6)
    axis.grid(False)
    axis.xaxis.pane.set_alpha(0.0)
    axis.yaxis.pane.set_alpha(0.0)
    axis.zaxis.pane.set_alpha(0.0)
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_manifold_comparison(
    pca_embedding: TSNEEmbedding,
    tsne_embedding: TSNEEmbedding,
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Show PCA and t-SNE side by side on identical points.

    This is the figure that makes the theory concrete: the linear projection
    leaves fraud smeared along the high-variance directions of the legitimate
    cloud, while the neighbourhood-preserving embedding pulls it into islands.

    Args:
        pca_embedding: 2-D PCA embedding.
        tsne_embedding: 2-D t-SNE embedding of the same rows.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib :class:`~matplotlib.figure.Figure`.

    Raises:
        ValueError: If either embedding is not 2-D.
    """
    for name, emb in (("PCA", pca_embedding), ("t-SNE", tsne_embedding)):
        if emb.n_components != 2:
            raise ValueError(f"{name} embedding must be 2-D, got {emb.n_components}-D.")

    apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))

    _scatter_classes(axes[0], pca_embedding)
    _style_embedding_axes(axes[0], "PCA")
    explained = pca_embedding.params.get("explained_variance")
    subtitle = (
        f"{explained:.1%} of variance in 2 components" if explained else "linear projection"
    )
    # Two-line titles: the panels are adjacent, so a single long line collides
    # with its neighbour at common figure widths.
    axes[0].set_title(f"PCA — global variance\n{subtitle}; classes stay entangled", fontsize=11)

    _scatter_classes(axes[1], tsne_embedding)
    _style_embedding_axes(axes[1], "t-SNE")
    axes[1].set_title(
        "t-SNE — local neighbourhoods\nfraud pulls into separable islands", fontsize=11
    )

    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=7, color=CLASS_COLORS[0],
               label=CLASS_LABELS[0]),
        Line2D([], [], marker="o", linestyle="none", markersize=7, color=CLASS_COLORS[1],
               label=CLASS_LABELS[1]),
    ]
    fig.legend(handles=handles, loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_variance_curve(
    curve: dict[str, np.ndarray],
    threshold: float = 0.95,
    output_path: Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot the cumulative explained-variance curve with the retention cutoff.

    Args:
        curve: Output of :func:`~fraud_detection.dimensionality.reduction.variance_curve`.
        threshold: Retention target to annotate.
        output_path: If given, the figure is saved here.
        dpi: Raster resolution.

    Returns:
        The matplotlib :class:`~matplotlib.figure.Figure`.
    """
    apply_theme()
    fig, axis = plt.subplots(figsize=(7.4, 4.6))

    components = curve["components"]
    cumulative = curve["cumulative"]
    k = int(np.searchsorted(cumulative, threshold) + 1)

    axis.plot(components, cumulative, color=CLASS_COLORS[0], marker="o", markersize=4)
    axis.axhline(threshold, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    axis.axvline(k, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    axis.scatter([k], [cumulative[k - 1]], s=70, color=CLASS_COLORS[1], zorder=5,
                 edgecolors=SURFACE, linewidths=1.5)
    axis.annotate(
        f"{k} components retain {cumulative[k - 1]:.1%}",
        xy=(k, cumulative[k - 1]),
        xytext=(8, -18),
        textcoords="offset points",
        fontsize=9,
        color=INK_SECONDARY,
    )

    axis.set_xlabel("Principal components retained")
    axis.set_ylabel("Cumulative explained variance")
    axis.set_ylim(0, 1.02)
    axis.set_title("Variance is spread thinly — there is little to truncate for free")
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def _save(fig: Figure, output_path: Path | None, dpi: int) -> None:
    """Persist a figure if a destination was supplied."""
    if output_path is None:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    logger.info("Wrote figure %s", output_path)


__all__ = [
    "TSNEEmbedding",
    "compute_pca_embedding",
    "compute_tsne_embedding",
    "plot_manifold_comparison",
    "plot_tsne_2d",
    "plot_tsne_3d",
    "plot_variance_curve",
    "stratified_subsample",
]
