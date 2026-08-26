"""Shared fixtures.

The tests never touch the 144 MB real dataset: they run against a small
synthetic frame with the same schema. That keeps the suite fast enough to run on
every commit and makes it independent of a file that cannot be checked in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_frame(n_rows: int = 2_000, n_fraud: int = 40, seed: int = 0) -> pd.DataFrame:
    """Build a synthetic frame with the credit-card dataset's schema.

    Args:
        n_rows: Total rows.
        n_fraud: Positive-class rows.
        seed: RNG seed.

    Returns:
        A dataframe with ``Time``, ``V1``..``V28``, ``Amount`` and ``Class``.
    """
    rng = np.random.default_rng(seed)
    components = rng.normal(size=(n_rows, 28))
    labels = np.zeros(n_rows, dtype=np.int8)
    fraud_idx = rng.choice(n_rows, size=n_fraud, replace=False)
    labels[fraud_idx] = 1
    # Give the positive class a detectable shift so metrics are not degenerate.
    components[fraud_idx, :5] += 2.5

    frame = pd.DataFrame(components, columns=[f"V{i}" for i in range(1, 29)])
    frame.insert(0, "Time", np.sort(rng.uniform(0, 172_800, size=n_rows)))
    frame["Amount"] = rng.lognormal(mean=3.0, sigma=1.2, size=n_rows).round(2)
    frame["Class"] = labels
    return frame


@pytest.fixture
def frame() -> pd.DataFrame:
    """A synthetic dataset with the production schema."""
    return make_frame()


@pytest.fixture
def features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The synthetic dataset split into features and target."""
    return frame.drop(columns=["Class"]), frame["Class"]
