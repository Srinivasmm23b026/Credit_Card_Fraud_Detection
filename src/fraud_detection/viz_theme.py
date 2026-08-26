"""Shared visual language for every figure the pipeline emits.

One theme module means the t-SNE scatter, the PR curves, the confusion matrices
and the benchmark bars read as a single system rather than as five unrelated
matplotlib defaults.

Palette rules encoded here
--------------------------
* **Categorical hues are assigned in a fixed order, never cycled.** Slot 1 is
  always the first entity, slot 2 the second, and a filter that removes a series
  never repaints the survivors.
* **Scatter plots cap at three categorical slots.** In a dense scatter the eye
  compares every pair of colours at once, and only the first three slots stay
  separable under colour-vision deficiency at that bar.
* **Sequential encoding is one hue, light to dark** (confusion-matrix heatmaps).
  Never a rainbow.
* **Text wears ink tokens, never the series colour** — a coloured mark beside a
  label carries the identity, so hue is never the only channel.
"""

from __future__ import annotations

from typing import Final

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# --- Categorical slots (fixed order) ------------------------------------------
SERIES: Final[tuple[str, ...]] = (
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
)
SCATTER_SAFE_SLOTS: Final[int] = 3
"""Maximum categorical series in an all-pairs form (scatter/bubble)."""

# --- Sequential ramp (single hue, light -> dark) ------------------------------
SEQUENTIAL_BLUE: Final[tuple[str, ...]] = (
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)

# --- Chrome and ink -----------------------------------------------------------
SURFACE: Final[str] = "#fcfcfb"
INK_PRIMARY: Final[str] = "#0b0b0b"
INK_SECONDARY: Final[str] = "#52514e"
INK_MUTED: Final[str] = "#898781"
GRIDLINE: Final[str] = "#e1e0d9"
AXIS: Final[str] = "#c3c2b7"

# --- Status (reserved; never reused as a series colour) -----------------------
STATUS_GOOD: Final[str] = "#0ca30c"
STATUS_CRITICAL: Final[str] = "#d03b3b"

#: Class-identity colours. Fraud takes slot 2 so the rare class is the warm mark
#: on a cool field, and both are always accompanied by a label or legend.
CLASS_COLORS: Final[dict[int, str]] = {0: SERIES[0], 1: SERIES[1]}
CLASS_LABELS: Final[dict[int, str]] = {0: "Legitimate", 1: "Fraud"}

#: Fixed model -> slot mapping, so a model keeps its colour across every figure.
MODEL_COLORS: Final[dict[str, str]] = {
    "logistic_regression": SERIES[0],
    "random_forest": SERIES[1],
    "xgboost": SERIES[2],
}

SEQUENTIAL_CMAP: Final[LinearSegmentedColormap] = LinearSegmentedColormap.from_list(
    "fd_blue_sequential", list(SEQUENTIAL_BLUE)
)


def apply_theme() -> None:
    """Install the project's matplotlib rcParams.

    Idempotent: safe to call at the top of every notebook cell or script.
    Recessive grid and axes, thin marks, no chart junk.
    """
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "600",
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.8,
            "grid.alpha": 1.0,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK_SECONDARY,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.markersize": 6,
            "figure.dpi": 110,
            "axes.axisbelow": True,
        }
    )


def model_color(model_key: str, fallback_index: int = 0) -> str:
    """Return the fixed categorical colour for a model.

    Args:
        model_key: Registry key, e.g. ``"xgboost"``.
        fallback_index: Slot used when the key is not in the fixed mapping.

    Returns:
        Hex colour string.
    """
    return MODEL_COLORS.get(model_key, SERIES[fallback_index % len(SERIES)])


__all__ = [
    "AXIS",
    "CLASS_COLORS",
    "CLASS_LABELS",
    "GRIDLINE",
    "INK_MUTED",
    "INK_PRIMARY",
    "INK_SECONDARY",
    "MODEL_COLORS",
    "SCATTER_SAFE_SLOTS",
    "SEQUENTIAL_CMAP",
    "SERIES",
    "STATUS_CRITICAL",
    "STATUS_GOOD",
    "SURFACE",
    "apply_theme",
    "model_color",
]
