# Methodology — the decisions behind the numbers

This document is the technical companion to the README. The README says *what*
the pipeline does; this says *why*, and records the decisions a reviewer is most
likely to challenge.

---

## 1. The data-generating context

The MLG-ULB dataset is two days of European card transactions from September
2013, released by Worldline and the ULB Machine Learning Group.

| Property | Value | Consequence |
|---|---|---|
| Rows | 284,807 | Large enough that a 20 % holdout is meaningful |
| Positives | 492 (0.1727 %) | ~98 positives per test partition; every metric is noisy |
| Imbalance | 1:578 | Accuracy is unusable; ROC-AUC is misleading |
| Exact duplicates | 1,081 | Must be dropped before splitting |
| `V1..V28` | Published principal components | Already orthogonal — see §3 |
| `Time` | Seconds since first record | Monotone with row order; not a feature |
| `Amount` | Raw currency | Skewness 17.0, max 25,691, median 22 |

### The duplicate decision

1,081 rows are exact duplicates. Retaining them puts identical feature vectors
on both sides of a random split, which is a free answer for the test set. They
are dropped by default (`DataConfig.drop_duplicates=True`); `--keep-duplicates`
restores them for comparison with published results that did not remove them.

This matters for cross-study comparison: benchmarks that keep duplicates report
slightly higher numbers, and the difference is an artefact rather than a model
improvement.

---

## 2. Leakage control

Leakage is the failure mode that makes a fraud model look excellent in a
notebook and fail in production. Four controls, in the order they bind:

1. **The test partition is sealed at step 2** of `run_experiment` and read
   exactly once, at step 8. Nothing between those points — not the scaler, not
   the PCA basis, not the outlier detector, not the threshold — sees it.
2. **Everything fitted lives inside a `Pipeline`.** The scaler statistics and
   the PCA basis are learned in `pipeline.fit(x_fit, y_fit)` on the fit-fold,
   so calling `predict_proba` on the validation fold cannot leak by
   construction. A `.fit_transform()` on the full frame before splitting — the
   most common leak in published fraud notebooks — is structurally impossible
   here.
3. **The outlier filter runs per fold**, fitted on the fit-fold's majority class
   only. It is not a scikit-learn transformer, deliberately: transformers map
   rows to rows, this step *deletes* rows, and deleting rows is only ever
   legitimate on training data.
4. **The decision threshold is fitted, not chosen.** It is selected on
   out-of-fold training predictions and frozen before test scoring. Tuning a
   threshold on the test set is the quiet way benchmarks overstate themselves.

`tests/test_models.py::test_no_leakage_between_fold_fit_and_validation` asserts
that out-of-fold PR-AUC is strictly worse than in-sample PR-AUC — the signature
that appears if any of the above is broken.

---

## 3. The recursive-PCA problem

`V1..V28` are *already* principal components. Applying PCA again is not
compression, it is a **rotation of an already-orthogonal basis**, and it has an
asymmetric effect on the model families:

* **Linear models are rotation-invariant up to regularisation.** Logistic
  regression's decision function is a dot product; rotating the basis rotates
  the coefficient vector and leaves the fit essentially unchanged. The only
  effect is on the L2 penalty, which is applied in the rotated coordinates.
* **Axis-aligned tree splits are not rotation-invariant.** A tree tests
  `feature_j <= t`. If a discriminative direction is axis-aligned in the
  published basis, one split captures it. After an arbitrary rotation that same
  boundary needs a staircase of many splits to approximate — each one costing
  depth, sample support, and generalisation.

Because the variance spectrum of this dataset is close to flat — **28 of 31
components are needed to retain 95 % of the variance** — PCA discards almost
nothing, so there is no denoising benefit to offset the rotation cost.

Measured, as out-of-fold CV PR-AUC (from `artifacts/reports/ablation_grid.csv`):

| Model | no reduction | PCA(0.95) | Δ |
|---|---|---|---|
| Logistic Regression | 0.7065 | 0.7285 | **+0.022** (helps) |
| Random Forest | 0.7238 | 0.7198 | −0.004 |
| XGBoost | 0.7504 | 0.7328 | **−0.018** (hurts) |

The sign flips exactly along the rotation-invariance argument: the linear model
gains from decorrelation, the tree ensembles lose from the rotation. That is why
`ReductionConfig.method` defaults to `"none"` while the PCA/SVD spectrum
analysis still runs on every execution.

**Where reduction genuinely pays** — and why the code keeps it as a first-class
step rather than deleting it:

* Raw (un-anonymised) transaction features are heavily correlated — amount,
  balance, merchant risk score, velocity counters. There, decorrelation helps
  the linear model materially.
* Truncated SVD on sparse categorical expansions (merchant IDs, device
  fingerprints) is the standard, and it never densifies the matrix.
* Inference cost scales with feature count.

---

## 4. Outlier handling: the asymmetry argument

The covariance decomposition under class imbalance:

```
Σ = (1-π)·Σ₀ + π·Σ₁ + π(1-π)·(μ₁-μ₀)(μ₁-μ₀)ᵀ
```

With π = 0.0017, the between-class scatter term — the only term that separates
the classes — carries weight 0.0017, while the majority class's own scatter
carries 0.998. Two consequences:

1. Unsupervised variance maximisation is governed almost entirely by legitimate
   transactions. Cleaning that cloud is the only lever that meaningfully
   improves the conditioning of the projection.
2. A discriminative direction can sit below the variance cutoff and be
   truncated away. Variance is an unsupervised criterion; it has no obligation
   to preserve what a *supervised* task needs.

And the reason the detector must never see the minority class: fraud *is*
anomaly. Any unsupervised detector assigns it high anomaly scores by
construction. The empirical size of that effect is measured by
`contamination_diagnostics` and reported in the README — filtering on pooled
data would delete a majority of the fraud class.

### 4.1 The counter-argument the data actually made

The theory above says outlier suppression should help by improving the
conditioning of the projection. **Measured, it does the opposite**, and the
reason is worth more than the original argument.

XGBoost out-of-fold PR-AUC against the contamination rate
(`artifacts/reports/contamination_sweep_xgboost.csv`, no reduction, 5 folds):

| contamination | majority rows dropped per fold | CV PR-AUC |
|---|---|---|
| off | 0 | 0.8527 |
| 0.0005 | 90 | **0.8566** |
| 0.001 | 172 | 0.8408 |
| 0.0025 | 457 | 0.8190 |
| 0.005 | 916 | 0.7919 |
| 0.010 *(conventional default)* | 1,839 | 0.7504 |
| 0.020 | 3,611 | 0.7208 |

Monotone degradation past a very narrow window. The mechanism: an anomaly
detector fitted on legitimate transactions ranks as "most anomalous" precisely
the legitimate transactions that look least like the others — which, in a fraud
problem, means **the ones that look most like fraud**. Those are the *hard
negatives*, and they are the examples that define the decision boundary. A
discriminative model trained without them becomes over-confident in exactly the
region where precision is won or lost.

This is a general lesson about borrowing an unsupervised preprocessing step for
a supervised task: "unusual" and "uninformative" are different properties, and
outlier removal optimises for the wrong one. The conditioning argument in §4 is
still correct — it is simply worth far less than the hard negatives it costs.

The default contamination is therefore `0.0005` (the CV-selected optimum, and
statistically indistinguishable from off at ±0.034 fold standard deviation),
not the conventional `0.01`.

### Isolation Forest vs Elliptic Envelope

| | Isolation Forest | Elliptic Envelope |
|---|---|---|
| Assumption | None (density-free) | Single elliptical Gaussian mode |
| Mechanism | Expected path length to isolate a point under random axis-aligned splits | Mahalanobis distance under a robust (MCD) covariance |
| Complexity | O(n log n), subsample-friendly | MCD is expensive; fitted on a capped subsample |
| Correlation-aware | No (axis-aligned) | Yes (uses the covariance) |
| Default here | ✅ | Available via `--outlier-method elliptic_envelope` |

Isolation Forest is the default because the legitimate cloud is not a single
Gaussian mode — it is a mixture of behavioural segments, and a single ellipse
around it would flag whole segments as anomalous.

---

## 5. Why the threshold is part of the model

A class-weighted classifier's probabilities are not calibrated to the population
prior, so 0.5 carries no meaning. Reporting metrics at 0.5 for a
`class_weight='balanced'` model and at 0.5 for an unweighted model compares two
different operating points and calls it a model comparison.

Every model here is scored at **its own** F1-optimal threshold, selected on
out-of-fold predictions. That is the fair comparison: each model is given its
best shot at the same objective, and the resulting operating points are then
directly comparable.

The `cost` objective is the production-realistic alternative — it minimises
`c_FP · |FP| + Σ_{i∈FN} amount_i`, which is what an operations team actually
trades. F1 is the default only because it is the metric the benchmark is stated
in.

---

## 6. What would move these numbers further

Ranked by expected value, honestly assessed:

1. **Features, not models.** Velocity counters (transactions per card per hour),
   merchant-risk aggregates, deviation-from-cardholder-baseline. The published
   PCA basis destroyed exactly the entity structure these are built from, which
   caps every model on this dataset. This is worth more than any amount of
   hyperparameter search.
2. **Threshold policy per segment.** One global threshold across all amounts is
   crude; a high-value transaction deserves a lower bar than a €3 one.
3. **Hyperparameter search under the same CV protocol.** Worth a few points of
   PR-AUC, and cheap to add — `cross_validate_model` already returns the
   out-of-fold score a search would optimise.
4. **Calibration.** For a cost-based threshold to be principled, the
   probabilities should mean what they say; isotonic or Platt scaling on the
   out-of-fold predictions would fix that.
5. **Temporal validation.** The `--split temporal` mode is the honest simulation
   of deployment. Fraud drifts; a random split cannot see that.

---

## 7. Known limitations

* **~98 positives in the test partition.** Every test metric has a confidence
  interval several points wide. This is why the benchmark ships paired
  bootstrap intervals and a win-rate rather than a bare point estimate, and why
  a small lift should not be over-read.
* **Two days of data from 2013.** No seasonality, no drift, no concept change.
  A production system needs continuous retraining and monitoring that this
  benchmark does not model.
* **The cost model is illustrative.** `cost_per_false_positive = 5.0` is a
  placeholder; a real deployment substitutes measured review cost and
  customer-friction cost.
* **`Amount` is used in the cost metric and as a feature.** That is intentional
  but worth noting: value-recall and expected-cost numbers are sensitive to the
  amount distribution's long tail.
