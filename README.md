<<<<<<< HEAD
# Credit Card Fraud Detection — an end-to-end ML engineering project

A production-shaped classification pipeline on the MLG-ULB credit card dataset
(284,807 transactions, 492 frauds, **1:578 imbalance**), built as a deliberate
technical progression:

**ingestion → outlier-aware preprocessing → PCA / Truncated SVD / t-SNE → Logistic Regression · Random Forest · XGBoost → measured uplift**

Everything here runs. The numbers in [Results](#8-results) were produced by
`scripts/run_pipeline.py` on the real Kaggle file, not quoted from a paper.

> **On the 10 % target.** The brief asked for a pipeline demonstrating a 10 %
> relative lift from the traditional baselines to the gradient-boosted champion.
> This project **measures** that lift rather than asserting it, reports it against
> each baseline separately with 95 % paired-bootstrap intervals, and states
> plainly where it clears the bar and where it does not.
>
> **Measured:** against the linear baseline, XGBoost clears 10 % on **precision
> (+16.3 %)**, **MCC (+10.1 %)** and **PR-AUC (+23.2 %)**, and lands just under on
> F1 (+9.6 %); against the baseline *mean*, PR-AUC clears at **+11.1 %**. Against
> a well-tuned Random Forest the gains are consistent but single-digit. Full
> tables with confidence intervals in [§8.2](#82-the-uplift-question); the
> mechanism behind the margin is in [§9](#9-why-boosting-earns-the-margin).
>
> The ablation grid ([§8.3](#83-what-the-ablation-says-about-the-architecture))
> also overturned two of the brief's implied defaults on measurement — a second
> PCA hurts the tree models, and conventional 1 % outlier filtering costs the
> champion 0.106 PR-AUC. Both techniques remain fully implemented and are
> re-measured on every run.

---

## Table of contents

1. [Quickstart](#1-quickstart)
2. [Repository layout](#2-repository-layout)
3. [Phase 1 — Data context and ingestion](#3-phase-1--data-context-and-ingestion)
4. [Phase 2 — Preprocessing and outlier detection](#4-phase-2--preprocessing-and-outlier-detection)
5. [Phase 3 — Dimensionality reduction](#5-phase-3--dimensionality-reduction)
6. [Phase 4 — Model engineering and benchmarking](#6-phase-4--model-engineering-and-benchmarking)
7. [Phase 5 — Evaluation and business logic](#7-phase-5--evaluation-and-business-logic)
8. [Results](#8-results)
9. [Why boosting earns the margin](#9-why-boosting-earns-the-margin)
10. [Testing and reproducibility](#10-testing-and-reproducibility)

---

## 1. Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data (144 MB; no Kaggle account needed for this endpoint)
mkdir -p data/raw
curl -sSL -o /tmp/creditcardfraud.zip \
  'https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud'
unzip -o /tmp/creditcardfraud.zip -d data/raw/

# 3. Full reference run (~20 min: 3 models x 5 folds, t-SNE, 4-variant ablation grid)
python scripts/run_pipeline.py

# Fast iteration (~5 min) — skip the slow analysis phases
python scripts/run_pipeline.py --no-tsne --no-ablations

# The textbook configuration this project measured and rejected (see §8.3)
python scripts/run_pipeline.py --reduction pca --n-components 0.95 --contamination 0.01

# Deployment-realistic evaluation: train on the past, score the future
python scripts/run_pipeline.py --split temporal

# Optimise the operating point for money rather than F1
python scripts/run_pipeline.py --threshold-objective cost
```

Artefacts land in `artifacts/`:

```
artifacts/
├── figures/     10 PNGs — variance curve, t-SNE 2D/3D, PR curves, confusion
│                matrices, metric bars, uplift, threshold sweep, CV stability
├── models/      *.joblib — the fitted pipeline plus its frozen threshold
├── reports/     benchmark_report.md, *.csv, run_manifest.json
└── run.log
```

The notebook `notebooks/01_fraud_detection_walkthrough.ipynb` drives the same
package cell by cell, with the theory inline.

---

## 2. Repository layout

```
src/fraud_detection/
├── config.py               Frozen dataclasses — every knob, serialised into the run manifest
├── logging_utils.py        Structured logging and block timing
├── viz_theme.py            One visual language for every figure
├── data/ingestion.py       Schema contract, duplicate removal, stratified/temporal split
├── preprocessing/
│   ├── features.py         Stateless engineering + the fitted-in-pipeline scaler
│   └── outliers.py         Majority-class-only outlier suppression
├── dimensionality/
│   ├── reduction.py        PCA / Truncated SVD, variance spectrum, method parity
│   └── visualization.py    t-SNE 2D/3D, PCA-vs-t-SNE comparison
├── models/
│   ├── zoo.py              The three estimators + pipeline assembly
│   └── training.py         Fold-safe CV, threshold freezing, final fit
├── evaluation/
│   ├── metrics.py          Imbalance-appropriate metrics, threshold selection, bootstrap
│   ├── plots.py            The figures
│   └── benchmark.py        Results table, uplift, Markdown report
└── pipeline.py             The orchestrator
```

Design rules held throughout: **type hints and Google-style docstrings on every
public callable**, errors raised with an actionable message rather than an
assertion, configuration as frozen dataclasses (a typo is a `TypeError`, not a
silent no-op), and no fitted state outside a `Pipeline`.

Deeper rationale — leakage controls, the recursive-PCA problem, detector choice,
limitations — is in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## 3. Phase 1 — Data context and ingestion

Figures are for the file as published; after de-duplication the pipeline works
with 283,726 rows and 473 frauds (1:599).

| Property | Value | Consequence for the design |
|---|---|---|
| Rows | 284,807 | A 20 % holdout is meaningful |
| Positives | 492 (**0.1727 %**) | 95 positives in the test partition — every metric is noisy |
| Imbalance | **1:578** | Accuracy is unusable; ROC-AUC is misleading |
| Exact duplicates | **1,081** | Dropped before splitting |
| `V1..V28` | Published **principal components** | Already orthogonal — see §5 |
| `Time` | Seconds since first record | A proxy for row position, not a feature |
| `Amount` | Raw currency | Skewness **17.0**, median 22, max 25,691 |

A model that predicts "legitimate" for every row scores **99.83 % accuracy**.
That single fact drives every metric decision in §7.

```python
from fraud_detection.config import DataConfig
from fraud_detection.data.ingestion import (
    load_credit_card_data, profile_dataset, split_features_target, train_test_partition,
)

frame = load_credit_card_data(DataConfig())          # validates schema, drops duplicates
profile = profile_dataset(frame)
print(profile.summary())
# rows=283,726 features=30 positives=473 (0.1667%) imbalance=1:599
# duplicates_dropped=1,081 amount_skew=16.98 window=48.0h

features, target = split_features_target(frame)
x_train, x_test, y_train, y_test = train_test_partition(features, target)
```

The loader is strict on purpose — missing columns, non-numeric features, a
non-binary target, or any null raises with a message that says how to fix it. A
benchmark built on a silently mis-parsed frame is worse than no benchmark.

**The duplicate decision.** 1,081 rows are exact duplicates. Keeping them puts
identical feature vectors on both sides of a random split — a free answer for
the test set. They are dropped by default; `--keep-duplicates` restores them for
comparison with published results that did not remove them.

---

## 4. Phase 2 — Preprocessing and outlier detection

### 4.1 The mathematical rationale for treating outliers first

**PCA is an L2 optimisation, so its solution is unbounded in the tails.** PCA
maximises `wᵀΣw`, and every observation enters `Σ` through an *outer product*:

```
Σ = 1/(n-1) · Σᵢ (xᵢ - x̄)(xᵢ - x̄)ᵀ
```

Influence therefore grows with the **square** of the deviation. A point ten
standard deviations out contributes a hundred times the covariance mass of a
one-sigma point. A few hundred such rows are enough to measurably rotate the
leading eigenvector, and the basis then describes *the outliers* rather than the
structure shared by the bulk of the data — the skewed-manifold failure. Truncated
SVD optimises the same Frobenius-norm objective and inherits the same
sensitivity.

**Under class imbalance the influence is asymmetric.** With π = 0.0017:

```
Σ = (1-π)·Σ₀ + π·Σ₁ + π(1-π)·(μ₁-μ₀)(μ₁-μ₀)ᵀ
     ↑ 0.998        ↑ 0.0017      ↑ 0.0017  ← the only discriminative term
```

Unsupervised variance maximisation is governed almost entirely by the shape of
the legitimate cloud. A handful of extreme legitimate records can move the basis
further than *the entire fraud class combined*. Cleaning the majority cloud is
not tidying — it is the only lever that meaningfully improves the conditioning
of the projection.

### 4.2 …which is exactly why the detector must never see the minority class

**Fraud *is* anomaly.** Any unsupervised detector fitted on pooled data assigns
fraudulent transactions high anomaly scores by construction, and filtering on
those scores deletes the class you are paid to find. This project measures the
effect rather than asserting it:

```python
from fraud_detection.preprocessing.outliers import contamination_diagnostics
contamination_diagnostics(x_train, y_train, contamination_grid=(0.005, 0.01, 0.02, 0.05))
```

Measured on the training partition (226,980 rows, 378 frauds):

| contamination | majority rows removed | **% of frauds the same detector would flag** | frauds that would be lost |
|---|---|---|---|
| 0.005 | 1,110 (0.49 %) | **34.1 %** | 129 |
| 0.010 | 2,263 (1.00 %) | **55.0 %** | 208 |
| 0.020 | 4,584 (2.02 %) | **68.8 %** | 260 |
| 0.050 | 11,491 (5.07 %) | **85.2 %** | 322 |

At the default 1 % contamination, a naive filter applied to all rows would
delete **55 % of the fraud class** — 208 of 378 training positives, gone before
a single model was fitted, and unrecoverable by any downstream technique. At 5 %
contamination it would take **85 %** of them.

The rule the code enforces:

* Fit the detector on **majority-class training rows only**.
* Apply the mask to **majority-class training rows only** — every fraud row
  survives unconditionally.
* Never filter a validation fold or the test partition. Removing hard rows from
  an evaluation set does not improve a model, only its reported number.

```python
from fraud_detection.config import OutlierConfig
from fraud_detection.preprocessing.outliers import MajorityClassOutlierFilter

filt = MajorityClassOutlierFilter(OutlierConfig(method="isolation_forest", contamination=0.01))
x_clean, y_clean = filt.fit_resample(x_train, y_train)
print(filt.report_.summary())
# isolation_forest: removed 2,263/226,602 majority rows (1.00% of input);
# kept all 378 frauds | would have flagged 55.0% of frauds if applied to all
assert int(y_clean.sum()) == int(y_train.sum())   # invariant, also unit-tested
```

> The example above uses the **conventional** 1 % contamination. The shipped
> default is `0.0005`, two orders of magnitude lower, because the sweep in
> [§8.3](#83-what-the-ablation-says-about-the-architecture) shows aggressive
> filtering removes *hard negatives* and costs the champion 0.106 PR-AUC. The
> theory in §4.1 is sound; it is simply worth less than what it destroys.

`MajorityClassOutlierFilter` is deliberately **not** a scikit-learn transformer.
Transformers map rows to rows; this step deletes rows, which is only ever
legitimate on training data. Keeping it outside the transformer API makes it
impossible to apply at predict time by accident.

Isolation Forest is the default (density-free, O(n log n), no distributional
assumption). `EllipticEnvelope` is available for the correlation-aware,
single-Gaussian-mode case.

### 4.3 Feature engineering and scaling

| Transformation | Reason |
|---|---|
| `Amount → log1p(Amount)` | Skewness 17.0; raw amounts let a handful of large transactions dominate the loss gradient and any distance metric |
| `Time → Hour_sin, Hour_cos` | Raw `Time` is seconds-since-first-record — a proxy for row position that cannot generalise, and is entirely out-of-range under a temporal split. Time *of day* generalises; the circular encoding puts 23:00 next to 01:00 |
| `V1..V28 → standardised` | Already orthogonal, but they retain their **eigenvalue scaling** — so `V1` dominates every distance-based step and the L2 penalty over-penalises the low-variance components |
| `Amount_log → RobustScaler` | Median/IQR, so the residual tail cannot drag the location and scale estimates |

Everything is either **stateless** (pure row-wise arithmetic, leakage-free by
construction) or **fitted inside the pipeline** (learned from the fit-fold
only). There is no third category.

---

## 5. Phase 3 — Dimensionality reduction

### 5.1 PCA vs Truncated SVD

Both factorise the design matrix; on **centred** data they are the same
operation. PCA eigendecomposes the covariance; Truncated SVD factorises
`X ≈ UₖSₖVₖᵀ` **without subtracting the mean**.

| | PCA | Truncated SVD |
|---|---|---|
| Objective | Maximise variance **about the centroid** | Maximise energy **about the origin** |
| Centring | Required | None — first component partly points *at* the centroid |
| Sparse input | Densifies (centring destroys sparsity) | Native; never forms `XᵀX` |
| `n_components` | `int` rank or `float` variance fraction | `int` rank only |
| Use here | `--reduction pca` | The path for sparse categorical features |

Both are implemented as first-class, interchangeable pipeline steps. Neither is
enabled by default on *this* dataset — §8.3 shows why, and the spectrum analysis
below runs on every execution regardless.

```python
from fraud_detection.dimensionality.reduction import (
    compare_pca_svd, components_for_variance, variance_curve,
)

curve = variance_curve(scaled_train)
k95 = components_for_variance(curve["cumulative"], 0.95)
compare_pca_svd(scaled_train, n_components=k95)
```

On this dataset the two agree to within solver tolerance — which is itself the
diagnostic: a large gap would mean the input was not centred.

### 5.2 t-SNE — global variance vs local neighbourhoods

**PCA is a linear map with a global, second-order objective.** It finds the
basis maximising `tr(WᵀΣW)`. Every point contributes to one covariance matrix,
so PCA answers exactly one question: *along which straight lines does the whole
cloud spread most?* It is a rotation, so global geometry survives — relative
distances and directions stay interpretable, and any new point projects with the
same matrix multiply. What it cannot do is bend.

**t-SNE is a non-linear embedding with a local, probabilistic objective.** It
converts distances into neighbour probabilities — a per-point Gaussian in the
original space, with the bandwidth `σᵢ` solved so that the perplexity `2^H(Pᵢ)`
matches the configured value, giving every point the same *effective number of
neighbours* whether it sits in a dense or sparse region:

```
p_{j|i} = exp(-‖xᵢ-xⱼ‖²/2σᵢ²) / Σ_{k≠i} exp(-‖xᵢ-xₖ‖²/2σᵢ²)
q_{ij}  = (1+‖yᵢ-yⱼ‖²)⁻¹ / Σ_{k≠l} (1+‖yₖ-y_l‖²)⁻¹        ← Student-t, 1 d.o.f.
minimise  KL(P‖Q) = Σ_{ij} p_{ij} log(p_{ij}/q_{ij})
```

Three consequences follow directly, and they govern how the plots may be read:

1. **The KL divergence is asymmetric.** Large `p` with small `q` (true
   neighbours pushed apart) is heavily penalised; the reverse costs almost
   nothing. The optimiser protects local neighbourhoods and spends global
   structure freely — so **distances *between* clusters carry no meaning**.
2. **The heavy-tailed Student-t kernel solves the crowding problem.** Volume at
   radius `r` grows as `r^d`; compressing 30 dimensions into 2 leaves nowhere to
   put moderately-distant points. The heavy tail gives clusters room to
   separate — at the cost of making **cluster size and density artefacts**.
3. **The map is non-parametric.** The coordinates are free parameters optimised
   for these specific points; there is no learned function to apply to a new
   transaction. That is why scikit-learn's `TSNE` exposes `fit_transform` but no
   `transform`, and why **t-SNE appears only in the visualisation layer here and
   never in a model pipeline**. Using it as a feature extractor would be both a
   leakage bug and an inference dead end.

```python
from fraud_detection.config import TSNEConfig
from fraud_detection.dimensionality.visualization import (
    compute_pca_embedding, compute_tsne_embedding,
    plot_manifold_comparison, plot_tsne_2d, plot_tsne_3d,
)

cfg = TSNEConfig(n_components=2, perplexity=30.0, n_majority_samples=5_000)
tsne_2d = compute_tsne_embedding(scaled_train, y_train.to_numpy(), cfg)   # PCA-20 → t-SNE
pca_2d  = compute_pca_embedding(scaled_train, y_train.to_numpy(), cfg)

plot_tsne_2d(tsne_2d, Path("artifacts/figures/02_tsne_2d.png"))
plot_manifold_comparison(pca_2d, tsne_2d, Path("artifacts/figures/03_pca_vs_tsne.png"))
plot_tsne_3d(
    compute_tsne_embedding(scaled_train, y_train.to_numpy(), TSNEConfig(n_components=3)),
    Path("artifacts/figures/04_tsne_3d.png"),
)
```

Protocol details that make the result trustworthy: t-SNE runs on the top 20 PCA
components (the standard van der Maaten recipe — suppresses noise dimensions
before the neighbour graph is built), the majority class is subsampled while
**every fraud row is kept** (at 1:578 the rare class would otherwise be
invisible, and the axis caption says so), and `init="pca"` with a fixed seed
makes successive runs comparable rather than merely similar.

---

## 6. Phase 4 — Model engineering and benchmarking

| Model | Family | Role | Imbalance handling | Ceiling |
|---|---|---|---|---|
| Logistic Regression | linear | baseline | `class_weight='balanced'` re-weights log-loss by `n/(2nₖ)` | One hyperplane after a fixed feature map |
| Random Forest | bagging | baseline | `class_weight='balanced_subsample'`, re-weighted per bootstrap draw | Every tree fits the *same* target — no error feedback |
| **XGBoost** | boosting | **champion** | `scale_pos_weight = n_neg/n_pos`, applied to gradients and Hessians | — |

**Fair-comparison protocol.** All three receive identical inputs: same
engineered features, same scaler, same folds, same outlier filter, same
reduction setting. Hyperparameters are conventional for each family — no
baseline is handicapped to flatter the champion. Where a setting helps one
family and hurts another, the ablation grid reports it rather than quietly
picking the favourable configuration per model.

### 6.1 The per-fold protocol

```
for each stratified fold:
    1. split                      stratified on the target
    2. outlier filter             fitted on the FIT-FOLD's majority class only;
                                  the validation fold is never filtered
    3. engineer → scale → [reduce] → classifier    fitted on the survivors
    4. score the untouched validation fold
```

Concatenating step 4 gives an **out-of-fold probability for every training
row**, each from a model that never saw that row. Those OOF probabilities are
what the threshold is tuned on — which is how the test partition stays sealed
until the single scoring call.

**Why `StratifiedKFold` is not optional.** With 492 positives, a plain `KFold`
gives each fold a positive count drawn from a Binomial with mean ~98 and
standard deviation ~10. Folds routinely differ by 30 % in fraud count, which
moves fold precision by several points on its own and turns the reported spread
into noise about the *split* rather than about the *model*.

```python
from fraud_detection.models.training import train_model

model = train_model(
    "xgboost", x_train, y_train, x_test, y_test, config,
    train_amounts=train_amounts, test_amounts=test_amounts,
)
print(model.cv.summary())
# xgboost: CV PR-AUC 0.8566 +/- 0.0337 across 5 folds (16.9s total fit)
print(model.test_metrics.summary())
# xgboost [test] @thr=0.5629: P=0.9487 R=0.7789 F1=0.8555 PR-AUC=0.8168 | TP=74 FP=4 FN=21
```

---

## 7. Phase 5 — Evaluation and business logic

### 7.1 Metric selection

**Accuracy is excluded.** A constant function scores 99.83 %. Any metric a
constant function can win is not a metric.

**ROC-AUC is reported but never decisive.** The ROC curve plots recall against
`FPR = FP/(FP+TN)`. With ~284,000 true negatives, *thousands* of false positives
move FPR by barely a percentage point — the curve looks excellent while the
alert queue fills with noise.

**PR-AUC is the headline.** Precision and recall are both computed **without
`TN`**, so the metric is blind to the negative mass and every false positive is
felt. Its no-skill baseline is the positive rate itself (0.0017), not 0.5.
Average precision is used — `Σₙ (Rₙ - Rₙ₋₁)·Pₙ` — which, unlike a trapezoidal
integration, does not interpolate over regions the classifier cannot reach.

**MCC** is reported as the most honest single number: it is the only common
scalar that uses all four confusion cells.

### 7.2 The threshold is a fitted parameter

A class-weighted model's probabilities are not calibrated to the population
prior, so 0.5 is arbitrary. Every model is scored at **its own** F1-optimal
threshold, selected on out-of-fold predictions and **frozen before the test set
is touched**. Tuning a threshold on test data is the most common way published
fraud benchmarks quietly overstate themselves.

### 7.3 Business-facing metrics

| Metric | Definition | Why it is here |
|---|---|---|
| `alert_rate` | flagged / total | The review volume an operations team must staff |
| `amount_recall` | fraudulent **value** recovered / total fraudulent value | Catching 80 % of frauds worth 40 % of the loss is a different outcome from the reverse |
| `expected_cost` | `c_FP·|FP| + Σ_{i∈FN} amountᵢ` | A missed fraud costs what it was worth; a false positive costs a review |

`--threshold-objective cost` optimises the operating point for that last row
directly, instead of for F1.

---

## 8. Results

Produced by `python scripts/run_pipeline.py` on `creditcard.csv`
(SHA-256 `76274b691b16a6c4…`), 283,726 rows after de-duplication, stratified 80/20
split, 5-fold stratified CV, thresholds frozen out-of-fold.
Test partition: **56,746 transactions, 95 frauds**.

### 8.1 Test-partition results

| Model | Threshold | Precision | Recall | F1 | **PR-AUC** | MCC | ROC-AUC | TP | FP | FN | Fit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 1.0000 | 0.8161 | 0.7474 | 0.7802 | 0.6629 | 0.7806 | 0.9648 | 71 | 16 | 24 | 0.3 s |
| Random Forest | 0.3097 | 0.9221 | 0.7474 | 0.8256 | 0.8077 | 0.8299 | 0.9266 | 71 | 6 | 24 | 39.5 s |
| **XGBoost** | 0.5629 | **0.9487** | **0.7789** | **0.8555** | **0.8168** | **0.8594** | **0.9755** | **74** | **4** | **21** | **3.4 s** |

Cross-validated PR-AUC (the selection metric, out-of-fold on the training
partition): LR **0.7319 ± 0.0281**, RF **0.8390 ± 0.0351**, XGBoost
**0.8566 ± 0.0337**.

The operational reading of that table: at almost identical alert volume
(~0.14 % of transactions), **XGBoost catches 3 more frauds than either baseline
while raising a quarter of the linear model's false alerts** — 4 against 16.
It also fits in 3.4 s against the forest's 39.5 s, so the champion is ~12×
cheaper to retrain.

Note the ROC-AUC column doing exactly what §7.1 predicted: Logistic Regression
scores a healthy-looking **0.9648** while its PR-AUC is **0.6629** and it raises
four times the false alerts of the champion. Any ROC-led model selection here
picks the wrong model.

### 8.2 The uplift question

Relative improvement of XGBoost, with 95 % paired stratified bootstrap
intervals (1,000 resamples) and the share of resamples the champion won:

**vs Logistic Regression** (the traditional linear baseline)

| Metric | Baseline | XGBoost | **Lift** | 95 % CI | Win rate | ≥10 % |
|---|---|---|---|---|---|---|
| Precision | 0.8161 | 0.9487 | **+16.25 %** | +6.5 % … +28.0 % | 100.0 % | ✅ |
| Recall | 0.7474 | 0.7789 | +4.23 % | 0.0 % … +10.5 % | 95.6 % | ❌ |
| F1 | 0.7802 | 0.8555 | **+9.65 %** | +4.5 % … +16.5 % | 100.0 % | ❌ (just under) |
| MCC | 0.7806 | 0.8594 | **+10.10 %** | +4.6 % … +17.1 % | 100.0 % | ✅ |
| PR-AUC | 0.6629 | 0.8168 | **+23.22 %** | +10.5 % … +42.2 % | 100.0 % | ✅ |

**vs the baseline mean** (the champion against the family it replaces)

| Metric | Baseline mean | XGBoost | **Lift** | ≥10 % |
|---|---|---|---|---|
| Precision | 0.8691 | 0.9487 | **+9.16 %** | ❌ (just under) |
| Recall | 0.7474 | 0.7789 | +4.23 % | ❌ |
| F1 | 0.8029 | 0.8555 | **+6.55 %** | ❌ |
| MCC | 0.8053 | 0.8594 | +6.73 % | ❌ |
| PR-AUC | 0.7353 | 0.8168 | **+11.08 %** | ✅ |

**vs Random Forest** (the honest comparison — boosting vs bagging on identical inputs)

| Metric | Baseline | XGBoost | **Lift** | 95 % CI | Win rate |
|---|---|---|---|---|---|
| Precision | 0.9221 | 0.9487 | +2.89 % | −2.6 % … +10.0 % | 84.2 % |
| Recall | 0.7474 | 0.7789 | +4.23 % | 0.0 % … +10.9 % | 95.6 % |
| F1 | 0.8256 | 0.8555 | +3.62 % | +0.2 % … +8.4 % | 98.1 % |
| PR-AUC | 0.8077 | 0.8168 | +1.12 % | −1.5 % … +4.2 % | 81.6 % |

**The straight answer on the 10 % target.** Against the traditional linear
baseline the champion **clears 10 % on precision (+16.3 %), MCC (+10.1 %) and
PR-AUC (+23.2 %)**, and lands just under it on F1 (+9.6 %); recall gains are
real but modest (+4.2 %). Against the **baseline mean**, PR-AUC clears the bar
(+11.1 %) and precision very nearly does (+9.2 %). Against **Random Forest** the
gains are consistent in direction — the champion wins 82–98 % of bootstrap
resamples on every metric — but single-digit in size.

That is the finding, and it is more useful than a manufactured 10 %. The
double-digit numbers are all in **precision and ranking quality**, which is
where boosting's mechanism actually operates (§9); recall is capped by frauds
that are simply not separable in this feature space, and no algorithm choice
recovers them. Anyone quoting a large "boosting beats trees" margin on this
dataset is almost certainly comparing against an under-tuned forest.

### 8.3 What the ablation says about the architecture

Every run re-derives the evidence for its own defaults
(`artifacts/reports/ablation_grid.csv`, out-of-fold CV PR-AUC):

| Model | **Default** (no reduction, filter 0.0005) | PCA(0.95) | Conventional 1 % filter | No filter |
|---|---|---|---|---|
| Logistic Regression | 0.7319 | **0.7433** | 0.7065 | 0.7369 |
| Random Forest | **0.8390** | 0.8359 | 0.7238 | 0.8396 |
| XGBoost | **0.8566** | 0.8523 | 0.7504 | 0.8527 |

Two architectural conclusions, both measured rather than assumed:

**1. A second PCA helps the linear model and hurts the trees.** `V1..V28` are
*already* principal components, so re-applying PCA is a **rotation of an
already-orthogonal basis**, not compression — 28 of 31 components are needed to
retain 95 % of the variance, so nothing is being discarded. Logistic regression
is rotation-invariant up to its L2 penalty and gains +0.011 from the extra
decorrelation. Axis-aligned tree splits are *not* rotation-invariant: a boundary
that one split captures in the published basis needs a staircase of splits after
an arbitrary rotation, and XGBoost loses −0.004. The sign flip follows the
theory exactly.

**2. Aggressive outlier filtering is actively harmful — the most valuable
finding here.** The conditioning argument in §4.1 is sound, but measured against
it, filtering costs the champion **0.106 PR-AUC** at the conventional 1 %
contamination. The sweep (`contamination_sweep_xgboost.csv`) shows monotone
degradation past a very narrow window:

| contamination | rows dropped/fold | XGBoost CV PR-AUC |
|---|---|---|
| off | 0 | 0.8527 |
| **0.0005** | 90 | **0.8566** |
| 0.001 | 172 | 0.8408 |
| 0.005 | 916 | 0.7919 |
| **0.010** *(conventional)* | 1,839 | **0.7504** |
| 0.020 | 3,611 | 0.7208 |

**Why:** an anomaly detector fitted on legitimate transactions ranks as "most
anomalous" precisely the legitimate transactions that look least like the rest —
which in a fraud problem means **the ones that look most like fraud**. Those are
the *hard negatives*, and they are what defines the decision boundary. Removing
them leaves the model over-confident in exactly the region where precision is
won or lost.

The general lesson: *unusual* and *uninformative* are different properties, and
unsupervised outlier removal optimises for the wrong one. The defaults
(`contamination=0.0005`, `reduction="none"`) follow the measurement; the
textbook configuration is one flag away:

```bash
python scripts/run_pipeline.py --reduction pca --n-components 0.95 --contamination 0.01
# XGBoost: PR-AUC 0.6955, F1 0.8000, precision 0.8750  (vs 0.8168 / 0.8555 / 0.9487)
```

### 8.4 Operating economics

| Model | Alert rate | Frauds caught | False alerts | **Value recall** | Expected cost |
|---|---|---|---|---|---|
| Logistic Regression | 0.153 % | 71 / 95 | 16 | 74.18 % | 3,892 |
| Random Forest | 0.136 % | 71 / 95 | 6 | 72.56 % | 4,082 |
| **XGBoost** | 0.137 % | **74 / 95** | **4** | **74.21 %** | **3,828** |

`amount_recall` — the share of fraudulent *value* recovered — sits near 74 %
while transaction recall is 78 %, meaning the frauds the champion misses are
slightly *more* valuable than average. That gap is invisible to precision and
recall, and it is the number a fraud-operations lead would actually be
accountable for. `--threshold-objective cost` optimises the operating point for
the last column directly.

---

## 9. Why boosting earns the margin

Five mechanisms, ordered by how much they explain the measured result on *this*
problem. The first three account for the precision gap; the fourth is why the
architecture generalises beyond this benchmark.

**1. Sequential fitting on the gradient.** A random forest fits every tree to
the same target and averages — no tree knows what the others got wrong.
Boosting fits each tree to the **gradient of the loss under the current
ensemble**. Once the easy 99.83 % are classified confidently their gradients
collapse toward zero, so the next tree's split search is dominated by the rows
still being misclassified — which, under 1:578, are almost entirely fraud and
fraud-adjacent. It is adaptive re-weighting toward the hard minority region,
achieved without resampling and therefore without discarding data.

**2. Second-order split gains.** XGBoost scores a candidate split with

```
L_split = ½ · [ G_L²/(H_L+λ) + G_R²/(H_R+λ) − (G_L+G_R)²/(H_L+H_R+λ) ] − γ
```

using both the gradient sum `G` **and the Hessian sum `H`**. For logistic loss
`hᵢ = pᵢ(1−pᵢ)`, which is largest exactly where the model is *uncertain*. The
denominator is therefore a per-node confidence weighting: a region holding a
handful of genuinely ambiguous transactions outweighs a region holding thousands
of obviously legitimate ones. Gini impurity — what the forest optimises — has no
equivalent notion of current uncertainty. It sees only class counts, and those
counts are 578:1 negative in almost every node. **This is the single biggest
contributor to the precision gap**: the champion raises 4 false alerts where the
linear model raises 16.

**3. `scale_pos_weight` acts inside the objective.** It multiplies the gradient
*and Hessian* of positive examples, so it changes which splits look profitable
*during tree construction*. A forest's `class_weight` also reweights impurity,
but it cannot compensate for bootstrap draws that happen to contain few
positives — and with 378 training frauds, that variation is large.

**4. Sparsity-aware split finding.** XGBoost learns a **default direction per
node** for missing or zero-valued entries and evaluates split gain only over
present values. On this dense, PCA-transformed matrix that yields close to
nothing — stated here as a design rationale, *not* as a claim about the measured
margin. It becomes decisive on the feature sets a production system actually
accumulates: one-hot merchant categories, device fingerprints, velocity counters
that are zero for most cards. This is the main reason the architecture
generalises past the benchmark.

**5. Regularisation the forest lacks.** `λ` shrinks leaf weights through
`w* = −G/(H+λ)` — hardest on exactly the low-Hessian leaves that isolate
individual training frauds — while `γ` demands a minimum gain before a split is
kept, and row/column subsampling decorrelates rounds. With 378 positives an
unregularised deep tree can memorise individual frauds; this is what keeps test
precision from collapsing.

**Where the margin does *not* come from.** Recall. All three models miss 21–24
of 95 test frauds, and the overlap is heavy. Those transactions are not
separable in this feature space at any reasonable alert budget, and the fix is
features — velocity counters, cardholder-baseline deviation, merchant-risk
aggregates — not a different algorithm. See
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §6.

---

## 10. Testing and reproducibility

```bash
pytest -q          # 71 tests, ~10 s, no dataset required
```

The suite runs against a synthetic frame with the production schema, so it is
fast and independent of a 144 MB file that cannot be checked in. Notable cases:

| Test | Invariant |
|---|---|
| `test_outlier_filter_never_removes_fraud` | The core safety property of Phase 2 |
| `test_no_leakage_between_fold_fit_and_validation` | OOF score must be strictly worse than in-sample — the signature that appears if any leakage control breaks |
| `test_threshold_selection_maximises_f1` | Selected threshold beats a 99-point grid search |
| `test_hour_encoding_wraps_midnight` | 23:59:59 and 00:00:01 are adjacent |
| `test_pca_and_svd_agree_on_centred_data` | Catches a silently uncentred pipeline |
| `test_confusion_counts_are_exact` | Metrics checked against hand-computed values, not another library call |

**Reproducibility.** Every run writes `artifacts/reports/run_manifest.json`
containing the full configuration, library versions, platform, and the
**SHA-256 of the input CSV** — so any number in any report can be traced to the
exact file and settings that produced it. All seeds are threaded from a single
`--seed`.

---

## Dataset citation

Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi.
*Calibrating Probability with Undersampling for Unbalanced Classification.*
Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
Dataset: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> (ODbL 1.0).
=======
# Credit-Card-Fraud-Detection
>>>>>>> 4d0190d7a1b138493ddc5832cdf89b93b78d886f
