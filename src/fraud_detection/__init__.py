"""Production-grade credit card fraud detection.

The package is organised as a linear technical progression, one subpackage per
phase of the pipeline:

``fraud_detection.data``
    Schema-validated ingestion of the MLG-ULB credit card dataset.
``fraud_detection.preprocessing``
    Leakage-safe scaling and majority-class outlier suppression.
``fraud_detection.dimensionality``
    PCA / Truncated SVD feature extraction plus t-SNE visualisation.
``fraud_detection.models``
    The model zoo (Logistic Regression, Random Forest, XGBoost) and the
    stratified cross-validation trainer.
``fraud_detection.evaluation``
    Imbalance-appropriate metrics, plots, and the benchmark/uplift report.
``fraud_detection.pipeline``
    The orchestrator that wires the phases into one reproducible experiment.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
