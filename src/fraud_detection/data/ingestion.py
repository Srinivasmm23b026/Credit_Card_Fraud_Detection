"""Phase 1 - Data context and ingestion.

The public MLG-ULB credit card dataset (Worldline / ULB Machine Learning Group)
covers two days of European card transactions in September 2013:

===========================  ==============================================
Rows                         284,807
Positives (``Class == 1``)   492 (0.1727 %, roughly 1 fraud per 578 records)
Features                     ``Time``, ``V1``..``V28``, ``Amount``
``V1``..``V28``              Anonymised **principal components** published in
                             place of the raw fields, for confidentiality
``Time``                     Seconds elapsed since the first transaction
``Amount``                   Transaction value; heavily right-skewed (skew 17)
===========================  ==============================================

Two facts drive every downstream decision:

1. **The features are already a PCA basis.** They are mutually orthogonal and
   centred, but *not* unit-variance, because the published components retain
   their eigenvalue scaling. Any distance-based step (outlier detection, t-SNE)
   is therefore dominated by the leading components unless the matrix is scaled
   first. ``Time`` and ``Amount`` were left in raw units and are the only two
   columns on a wildly different scale.
2. **The imbalance is extreme.** A model that predicts "legitimate" for every
   row scores 99.83 % accuracy. Accuracy, ROC-AUC and any unweighted average are
   therefore near-useless here; the project reports precision, recall, F1 and
   PR-AUC instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_detection.config import DataConfig, SplitConfig
from fraud_detection.logging_utils import get_logger, timed

logger = get_logger(__name__)

DOWNLOAD_HINT: Final[str] = (
    "Dataset not found. Fetch it with:\n"
    "  mkdir -p data/raw\n"
    "  curl -sSL -o /tmp/creditcardfraud.zip \\\n"
    "    'https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud'\n"
    "  unzip -o /tmp/creditcardfraud.zip -d data/raw/\n"
    "Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
)


@dataclass(frozen=True)
class DatasetProfile:
    """Summary statistics describing the ingested dataset.

    Attributes:
        n_rows: Row count after cleaning.
        n_features: Feature column count (target excluded).
        n_positives: Number of fraudulent transactions.
        n_negatives: Number of legitimate transactions.
        positive_rate: Fraction of rows that are fraud.
        imbalance_ratio: Negatives per positive.
        n_duplicates_dropped: Exact duplicate rows removed during ingestion.
        amount_skew: Skewness of the transaction amount.
        mean_amount_fraud: Mean amount of fraudulent transactions.
        mean_amount_legit: Mean amount of legitimate transactions.
        time_span_hours: Observation window length in hours.
    """

    n_rows: int
    n_features: int
    n_positives: int
    n_negatives: int
    positive_rate: float
    imbalance_ratio: float
    n_duplicates_dropped: int
    amount_skew: float
    mean_amount_fraud: float
    mean_amount_legit: float
    time_span_hours: float

    def summary(self) -> str:
        """Return a human-readable multi-line summary."""
        return (
            f"rows={self.n_rows:,} features={self.n_features} "
            f"positives={self.n_positives:,} ({self.positive_rate:.4%}) "
            f"imbalance=1:{self.imbalance_ratio:.0f} "
            f"duplicates_dropped={self.n_duplicates_dropped:,} "
            f"amount_skew={self.amount_skew:.2f} "
            f"window={self.time_span_hours:.1f}h"
        )


def load_credit_card_data(config: DataConfig | None = None) -> pd.DataFrame:
    """Load and validate the credit card fraud dataset.

    The loader is deliberately strict: a benchmark built on a silently truncated
    or mis-typed frame is worse than no benchmark at all.

    Args:
        config: Ingestion settings. Defaults to :class:`DataConfig`.

    Returns:
        Cleaned dataframe with the target column present and integer-typed.

    Raises:
        FileNotFoundError: The CSV is missing (message includes fetch commands).
        ValueError: The schema, dtypes, or target encoding do not match the
            documented contract.
    """
    cfg = config or DataConfig()
    path = Path(cfg.csv_path)

    if not path.exists():
        raise FileNotFoundError(f"{path}\n{DOWNLOAD_HINT}")

    with timed(f"Reading {path.name} ({path.stat().st_size / 1e6:.0f} MB)", logger):
        try:
            frame = pd.read_csv(path)
        except (pd.errors.ParserError, UnicodeDecodeError) as exc:  # pragma: no cover
            raise ValueError(f"Could not parse {path} as CSV: {exc}") from exc

    _validate_schema(frame, cfg)

    n_duplicates = int(frame.duplicated().sum())
    if cfg.drop_duplicates and n_duplicates:
        frame = frame.drop_duplicates(ignore_index=True)
        logger.info(
            "Dropped %d exact duplicate rows (%.3f%%); identical records on both "
            "sides of a split inflate held-out scores.",
            n_duplicates,
            100 * n_duplicates / (len(frame) + n_duplicates),
        )

    frame[cfg.target] = frame[cfg.target].astype("int8")
    logger.info("Ingested frame: %s", profile_dataset(frame, cfg, n_duplicates).summary())
    return frame


def _validate_schema(frame: pd.DataFrame, cfg: DataConfig) -> None:
    """Assert the dataframe matches the documented dataset contract.

    Args:
        frame: Freshly parsed dataframe.
        cfg: Ingestion settings carrying the expected column names.

    Raises:
        ValueError: On missing columns, non-numeric features, empty frames, or a
            target that is not binary ``{0, 1}``.
    """
    if frame.empty:
        raise ValueError("Dataset is empty.")

    expected_components = [f"V{i}" for i in range(1, cfg.n_expected_features + 1)]
    required = [cfg.time_column, *expected_components, cfg.amount_column, cfg.target]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing expected columns: {missing}. "
            f"Found {len(frame.columns)} columns: {list(frame.columns)[:8]}..."
        )

    non_numeric = [
        column
        for column in required
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns where numerics are required: {non_numeric}")

    observed = set(pd.unique(frame[cfg.target].dropna()))
    if not observed.issubset({0, 1}):
        raise ValueError(f"Target '{cfg.target}' must be binary 0/1; observed {sorted(observed)}")
    if len(observed) < 2:
        raise ValueError(f"Target '{cfg.target}' contains a single class; cannot train.")

    n_missing = int(frame.isna().sum().sum())
    if n_missing:
        # The public file has none. If a mirror introduces them, fail loudly
        # rather than let an imputer silently invent transaction values.
        raise ValueError(f"Dataset contains {n_missing} missing values; expected none.")


def profile_dataset(
    frame: pd.DataFrame,
    config: DataConfig | None = None,
    n_duplicates_dropped: int = 0,
) -> DatasetProfile:
    """Compute the imbalance and distribution profile of a dataframe.

    Args:
        frame: Cleaned dataset including the target column.
        config: Column-name settings.
        n_duplicates_dropped: Reported verbatim in the profile.

    Returns:
        A populated :class:`DatasetProfile`.

    Raises:
        ValueError: If the frame contains no positive examples.
    """
    cfg = config or DataConfig()
    target = frame[cfg.target]
    n_positives = int((target == 1).sum())
    n_negatives = int((target == 0).sum())
    if n_positives == 0:
        raise ValueError("No positive (fraud) examples present; nothing to detect.")

    amount = frame[cfg.amount_column]
    time_span = float(frame[cfg.time_column].max() - frame[cfg.time_column].min()) / 3_600.0

    return DatasetProfile(
        n_rows=int(len(frame)),
        n_features=int(frame.shape[1] - 1),
        n_positives=n_positives,
        n_negatives=n_negatives,
        positive_rate=n_positives / len(frame),
        imbalance_ratio=n_negatives / n_positives,
        n_duplicates_dropped=int(n_duplicates_dropped),
        amount_skew=float(amount.skew()),
        mean_amount_fraud=float(amount[target == 1].mean()),
        mean_amount_legit=float(amount[target == 0].mean()),
        time_span_hours=time_span,
    )


def split_features_target(
    frame: pd.DataFrame, config: DataConfig | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the design matrix from the target vector.

    Args:
        frame: Cleaned dataset.
        config: Column-name settings.

    Returns:
        Tuple ``(X, y)`` where ``X`` excludes the target column.
    """
    cfg = config or DataConfig()
    features = frame.drop(columns=[cfg.target])
    target = frame[cfg.target].astype("int8")
    return features, target


def train_test_partition(
    features: pd.DataFrame,
    target: pd.Series,
    config: SplitConfig | None = None,
    time_column: str = "Time",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train and test partitions under the configured strategy.

    ``stratified``
        Preserves the fraud rate in both partitions. This is the comparable
        benchmark protocol used by the published literature on this dataset.

    ``temporal``
        Sorts by ``Time`` and holds out the tail. This is the honest simulation
        of deployment - the model only ever sees the past - and it usually
        scores a little lower, because fraud patterns drift within the window.

    Args:
        features: Design matrix.
        target: Binary target aligned to ``features``.
        config: Split settings.
        time_column: Column used to order rows for the temporal strategy.

    Returns:
        ``(X_train, X_test, y_train, y_test)`` with reset indices.

    Raises:
        ValueError: If the strategy is unknown, the temporal column is absent,
            or a partition would contain no positives.
    """
    cfg = config or SplitConfig()

    if cfg.strategy == "stratified":
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=target,
        )
    elif cfg.strategy == "temporal":
        if time_column not in features.columns:
            raise ValueError(f"Temporal split needs column '{time_column}'.")
        order = np.argsort(features[time_column].to_numpy(), kind="stable")
        cut = int(len(order) * (1.0 - cfg.test_size))
        train_idx, test_idx = order[:cut], order[cut:]
        x_train, x_test = features.iloc[train_idx], features.iloc[test_idx]
        y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]
    else:  # pragma: no cover - guarded by the Literal type
        raise ValueError(f"Unknown split strategy: {cfg.strategy!r}")

    for name, part in (("train", y_train), ("test", y_test)):
        if int((part == 1).sum()) == 0:
            raise ValueError(f"The {name} partition contains no fraud cases.")

    logger.info(
        "Split[%s]: train=%d (%d fraud, %.4f%%) | test=%d (%d fraud, %.4f%%)",
        cfg.strategy,
        len(y_train),
        int(y_train.sum()),
        100 * y_train.mean(),
        len(y_test),
        int(y_test.sum()),
        100 * y_test.mean(),
    )
    return (
        x_train.reset_index(drop=True),
        x_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


__all__ = [
    "DOWNLOAD_HINT",
    "DatasetProfile",
    "load_credit_card_data",
    "profile_dataset",
    "split_features_target",
    "train_test_partition",
]
