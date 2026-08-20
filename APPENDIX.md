# 📎 Technical Appendix

Technical companion to [`README.md`](README.md), which reports the same project for a
non-technical audience. The complete work is in [`capstone.ipynb`](capstone.ipynb):
data audit → cleaning → exploratory analysis → feature engineering → baseline models →
model tuning → model selection.

---

## 📂 Dataset

**Source:** [Heart Risk Progression Dataset](https://www.kaggle.com/datasets/vishardmehta/heart-risk-progression-dataset/data)
by *vishardmehta* on Kaggle.

- 5,500 patient records · 14 input features · no missing values
- Two targets: continuous `heart_disease_risk_score` (0–100) and its `risk_category` binning

The 14 inputs group the way the research question asks about them — the same grouping used in
the notebook and in [`README.md`](README.md):

| Group | Inputs |
|---|---|
| **Clinical & history** | `systolic_bp`, `diastolic_bp`, `cholesterol_mg_dl`, `bmi`, `age`, `family_history_heart_disease` |
| **Lifestyle** | `smoking_status`, `alcohol_units_per_week`, `diet_quality_score`, `stress_level` |
| **Wearable / activity** | `resting_heart_rate`, `daily_steps`, `physical_activity_hours_per_week`, `sleep_hours` |

Resting heart rate and sleep sit with the wearables because that is how a tracker supplies
them, which is the distinction the research question turns on.

> **Provenance.** This is a modeled/synthetic dataset: `heart_disease_risk_score` is a
> derived score rather than an observed clinical outcome, and `risk_category` bins it
> deterministically (Low < 25 ≤ Medium < 55 ≤ High). Because the target is generated from the
> features, models score very high (R² ≈ 0.98) — this reflects recovery of the underlying
> scoring pattern, not real-world predictive difficulty.

⚠️ **Leakage control.** The two targets are the same quantity, so both targets *and*
`Patient_ID` are dropped from the feature matrix.

---

## 📊 Exploratory Data Analysis

![Distributions of the key measurements](images/univariate_distributions.png)

Everything is close to symmetric except `alcohol_units_per_week` (skew ≈ 1.9) — the one
feature that clearly asks for a log transform. The target is censored: 482 patients (8.8%)
sit exactly on the 0 floor, a detail that comes back as a modeling problem in finding 2.

![Correlation between measurements and risk score](images/correlation_heatmap.png)

- Blood pressure is the strongest signal: systolic (r ≈ 0.90) and diastolic (r ≈ 0.81).
- Cholesterol (r ≈ 0.85), BMI (r ≈ 0.71), and age (r ≈ 0.69) follow.
- Protective factors correlate negatively: diet quality (r ≈ −0.53), physical activity
  (r ≈ −0.52), daily steps (r ≈ −0.48).
- `risk_category` is moderately imbalanced (Medium 2,244 · Low 1,838 · High 1,418), which
  drives the choice of evaluation metric below.

Ranking the continuous and ordinal inputs by |r| gives: systolic BP ≫ cholesterol >
diastolic BP > BMI ≈ age > diet quality ≈ physical activity > daily steps > resting heart
rate > stress > alcohol > sleep. The two categorical inputs are not in that matrix; their
group means point the same way — current smokers average ≈ 58 risk points against ≈ 31 for
never-smokers, and a family history shifts the mean by ≈ 9 points.

![Risk score by smoking status and family history](images/categorical_vs_risk_score.png)

![How each measurement separates the risk classes](images/class_separation_boxplots.png)

Systolic BP, cholesterol, BMI and age separate Low / Medium / High on their own, which is the
first hint that a linear decision boundary will be enough. Diastolic BP outranks BMI and age
on |r| but is left out of these two figures, because at r ≈ 0.91 with systolic it would only
redraw the same panel. The models' own ranking of the inputs is related but *not* identical to
this one — see finding 5, where the two are compared directly.

---

## 🛠️ Data Preparation

### Data cleaning

- Verified no missing values and no duplicate patients; all values clinically plausible.
- Encoded `risk_category` into ordered labels (Low → 0, Medium → 1, High → 2).
- Train/test split performed before any fitting or preprocessing (stratified for
  classification), so no transformer ever sees the test rows.

### Feature engineering

24 clinically-motivated features derived from the raw measurements. Every one is a **pure
function of the input columns (never the target)**, so it is leakage-safe and computed
identically at train and inference time via `engineer_features`.

- **Blood pressure** — `pulse_pressure`, `mean_arterial_pressure`, AHA-based `bp_category`.
- **Clinical bins** — `bmi_category` (WHO), `cholesterol_category`, `age_group`,
  `activity_level`, `alcohol_category`, capturing thresholds that raw values miss.
- **Lifestyle indicators** — `sleep_deficit`, `sedentary`, `healthy_lifestyle_score`,
  `risk_factor_count`, `lifestyle_index`.
- **Ratios & interactions** — `stress_sleep_ratio`, `stress_activity_ratio` (the divisor here
  can be zero — 417 patients report 0 activity hours — so it is guarded to NaN for the
  imputer; `sleep_hours` never reaches 0, so `stress_sleep_ratio` needs no guard), plus
  `age_bmi`, `age_systolic_bp`, `stress_sleep`, `stress_activity`.
- **Nonlinear / log transforms** — `age_squared`, `bmi_squared`, `cholesterol_squared`,
  `log_alcohol`, `log_daily_steps`.

### Preprocessing

`StandardScaler` for continuous features · `OneHotEncoder` for categoricals · median
`SimpleImputer` on the continuous and ordinal blocks (a no-op everywhere except
`stress_activity_ratio`, whose 417 guarded values are the only NaNs in the matrix) — all
inside a scikit-learn `Pipeline` + `ColumnTransformer` so every transformer fits on training
data only.

---

## 🤖 Models Evaluated

Untuned `LinearRegression` and balanced `LogisticRegression` set the baseline for each track:
R² **0.9786** / RMSE **3.537** on the risk score, and accuracy **0.9482** / balanced accuracy
**0.9510** / macro F1 **0.9490** on the category.

![Baseline confusion matrix](images/confusion_matrix.png)

Twelve candidates were then grid-searched, deliberately spanning model families rather than
tuning one family harder:

| Track | Candidates |
|---|---|
| **Regression** (`heart_disease_risk_score`) | Linear Regression · Ridge · Lasso · ElasticNet · KNN · Decision Tree · Random Forest |
| **Classification** (`risk_category`) | Logistic Regression · KNN · Decision Tree · SVM · Random Forest |

### Hyperparameter tuning

- Every candidate is the same `Pipeline(preprocessor → estimator)`, so imputation, scaling and
  encoding are re-fit **inside each CV fold** — the validation fold never informs the
  transformer.
- `GridSearchCV` with **5-fold cross-validation**: shuffled `KFold` for regression,
  `StratifiedKFold` for classification so every fold keeps the Low/Medium/High mix.
- Hyperparameters chosen on the **cross-validated training score only**; the 20% test split is
  untouched until the final comparison.
- **1,095 model fits across 12 candidates**, 41 s total.

Searched grids: `alpha` / `l1_ratio` (Ridge, Lasso, ElasticNet) · `C`, `penalty`, `solver`
(Logistic Regression) · `n_neighbors`, `weights`, `p` (KNN) · `max_depth`, `min_samples_leaf`,
`criterion`, `ccp_alpha` (Decision Tree) · `kernel`, `C`, `gamma` (SVM) · `n_estimators`,
`max_depth`, `min_samples_leaf` (Random Forest).

---

## 📈 Evaluation Metrics

**Regression → R² for model selection.** Scale-free, so it is directly comparable across every
candidate. **RMSE** and **MAE** are reported beside it because they are what a clinician
actually reads: a typical error of ±N points on the 0–100 risk scale.

**Classification → macro F1 for model selection.** Accuracy is the wrong selection metric
here: the classes are imbalanced (Medium 2,244 · Low 1,838 · High 1,418), so accuracy rewards
a model that leans on the majority class. Macro F1 averages F1 over the three classes with
equal weight, so the clinically critical **High**-risk class counts as much as Medium.
**Balanced accuracy** (mean per-class recall) is reported alongside as a recall-focused
cross-check, since a missed High-risk patient is the expensive error.

---

## 📊 Results

### Regression — `heart_disease_risk_score`

| Model | CV R² | Test R² | RMSE | MAE | Best params |
|---|---:|---:|---:|---:|---|
| **Linear Regression** ✅ | 0.9789 | 0.9786 | 3.537 | 2.809 | — |
| Ridge | 0.9789 | 0.9786 | 3.537 | 2.805 | `alpha=1` |
| Lasso | 0.9789 | 0.9786 | 3.534 | 2.804 | `alpha=0.001` |
| ElasticNet | 0.9789 | 0.9786 | 3.534 | 2.803 | `alpha=0.001, l1_ratio=0.9` |
| Random Forest | 0.9605 | 0.9664 | 4.434 | 3.436 | `max_depth=None, min_samples_leaf=1, n_estimators=200` |
| KNN | 0.9385 | 0.9429 | 5.779 | 4.465 | `n_neighbors=11, p=1, weights=distance` |
| Decision Tree | 0.9263 | 0.9410 | 5.875 | 4.491 | `ccp_alpha=0.0, max_depth=12, min_samples_leaf=10` |

**With the 0–100 clipping applied → R² 0.9815, RMSE 3.285, MAE 2.571.**

### Classification — `risk_category`

| Model | CV macro F1 | Accuracy | Balanced Acc | Macro F1 | Best params |
|---|---:|---:|---:|---:|---|
| **Logistic Regression** ✅ | 0.9349 | 0.9545 | 0.9581 | 0.9557 | `C=1, penalty=l1, solver=saga` |
| SVM | 0.9334 | 0.9527 | 0.9552 | 0.9537 | `C=10, gamma=scale, kernel=linear` |
| Random Forest | 0.8891 | 0.8973 | 0.8997 | 0.8995 | `max_depth=16, min_samples_leaf=1, n_estimators=400` |
| KNN | 0.8689 | 0.8773 | 0.8757 | 0.8795 | `n_neighbors=35, p=1, weights=distance` |
| Decision Tree | 0.8625 | 0.8582 | 0.8661 | 0.8594 | `criterion=entropy, max_depth=12, min_samples_leaf=20` |

![Model comparison](images/model_comparison.png)

---

## 🔍 Detailed Findings

### 1. Tuning changed almost nothing on the regression track — and that is the result

All four linear variants land on CV R² 0.9789, differing only in the fifth decimal. Ridge
picked `alpha=1` and Lasso `alpha=0.001` — penalties weak enough to barely bend the fit, from
grids reaching to 1000 and 1 respectively — so cross-validation effectively asked for *no*
regularization. With 4,400 training rows against ~50 encoded columns there is little to
over-fit, and the tie resolves to the simplest candidate.

The flexible models are strictly *worse*: Random Forest (R² 0.966), KNN (0.943) and a pruned
Decision Tree (0.941) all lose, and the forest costs ~20 s of search against 0.7 s. Trees
predict piecewise-constant values and cannot extrapolate a smooth continuous score, so the
ceiling is not the algorithm — the target genuinely is close to linear in the engineered
feature space.

### 2. The residual plot found what the grid search could not

![Regression diagnostics](images/regression_diagnostics.png)

The risk score is **censored**: it lives on 0–100 and 8.8% of patients sit exactly at the 0
floor. The unconstrained linear model extrapolates straight through it, handing 51 test
patients an impossible score (46 below 0, 5 above 100) — the diagonal streak in the middle
panel. Clipping predictions back to 0–100 is a domain constraint rather than a fitted
parameter, so it needs no cross-validation, and it improves test R² **0.9786 → 0.9815** and
RMSE **3.54 → 3.29 (−7%)** while removing a nonsensical output. After the correction, 88% of
patients are predicted within ±5 risk points with no fan or curvature in the residuals.

### 3. Classification tuning gave a real, if modest, gain — and a simpler model

L1-penalized Logistic Regression lifts macro F1 from the baseline **0.949 → 0.956** and
balanced accuracy from **0.951 → 0.958**. The L1 penalty also zeroes **55%** of the encoded
coefficients, so the tuned model is *simpler* than the untuned baseline as well as better. A
linear-kernel SVM is a close second at 0.954 — and the fact that the SVM grid chose
`kernel="linear"` over RBF independently confirms the regression track's verdict that the
structure here is linear.

### 4. No patient is ever misdiagnosed by more than one band

![Tuned confusion matrix](images/tuned_confusion_matrix.png)

| | pred Low | pred Medium | pred High |
|---|---:|---:|---:|
| **true Low** | 355 | 13 | 0 |
| **true Medium** | 14 | 418 | 17 |
| **true High** | 0 | 6 | 277 |

Every one of the 50 test errors (4.5% of 1,100 patients) is between *adjacent* categories —
the Low↔High cells are exactly zero. High-risk recall is **0.979**, and the six high-risk
patients the model misses are all placed in Medium, which still routes them to follow-up
rather than clearing them. Medium is the hardest class (recall 0.931), as expected: it is the
middle bin walled in by cut-points at 25 and 55, so its errors are borderline patients whose
true score sits a point or two either side of a threshold.

### 5. What drives the predictions

Two independent readings — permutation importance and the fitted coefficients — and they
agree with each other more than either agrees with the raw EDA ranking. That gap is
informative rather than contradictory, so all three are set side by side here.

![Permutation importance](images/feature_importance.png)

Permutation importance on the held-out test set, computed on the baseline pipelines before
tuning — the regression baseline *is* the selected model, and the classification baseline
differs from the winner only by its L1 penalty (ordered by the regression column; `—` means
the input fell outside the top 12 for that track):

| Input | Regression (R² drop) | Classification (bal-acc drop) |
|---|---:|---:|
| `age_systolic_bp` | 0.4318 | 0.0359 |
| `smoking_status` | 0.1010 | 0.0722 |
| `age_bmi` | 0.0878 | 0.0557 |
| `bmi_squared` | 0.0550 | — |
| `family_history_heart_disease` | 0.0518 | 0.0524 |
| `cholesterol_squared` | 0.0353 | 0.0157 |
| `age` | 0.0309 | 0.0376 |
| `bmi` | 0.0302 | — |
| `stress_level` | 0.0202 | 0.0107 |
| `physical_activity_hours_per_week` | 0.0160 | 0.0563 |
| `diet_quality_score` | 0.0134 | 0.0296 |
| `age_squared` | 0.0046 | 0.0426 |
| `cholesterol_mg_dl` | — | 0.0119 |
| `risk_factor_count` | — | 0.0203 |

**This is not the EDA ordering, and the difference is collinearity, not disagreement.**
Cholesterol has the second-strongest raw correlation (r ≈ 0.85) yet drops out of the
regression top 12, because shuffling `cholesterol_mg_dl` leaves `cholesterol_squared`
untouched to carry the same signal. Smoking rises to second for the opposite reason: it has no
engineered twin, so the whole of its contribution is exposed when it is shuffled. Permutation
importance answers *"what would this model lose without this column"*; the correlations answer
*"how strong is this factor"*. Where the two do agree is the shape of the answer: blood
pressure and age dominate — through their interaction term rather than separately — and
activity and diet both register. Note also that permutation importance is unsigned, so it says
which inputs matter but not in which direction; that is what the coefficients below add.

![Model coefficients](images/model_coefficients.png)

The coefficients tell the same story in signed form. The largest *magnitudes* in both models
belong to the two smoking dummies (one-hot shifts against the `Current` reference level) and
`family_history_heart_disease` (a passthrough 0/1 flag, so its coefficient is the shift from
no family history to a family history). Neither is on the same scale as the standardized
continuous features, so they are read separately. Among the scaled terms, `age_systolic_bp`
(age × systolic BP) is the largest positive coefficient in the regression — second overall,
between the two smoking dummies — followed by `age_bmi`, `bmi_squared` and
`cholesterol_squared`; each interaction outranks the raw measurements it is built from, which
matches clinical intuition: risk compounds when age, pressure and body mass rise together
rather than adding up independently.

Elevated blood pressure, cholesterol, BMI and age push risk up; smoking and family history add
substantially; physical activity and diet quality pull it down. Not smoking is the single
largest protective weight in the classifier. Among the modifiable measurements,
`physical_activity_hours_per_week` is the clear leader — the only one to reach the
classifier's top ten, at −2.61 per standard deviation against roughly −1.6 per standard
deviation for `diet_quality_score`. The other two **wearable-device** signals do *not* follow
it: in the tuned classifier `daily_steps` (+0.36) and `sleep_hours` (+0.18) carry small
positive weights, their protective association from the EDA having been absorbed by the
collinear activity and lifestyle terms. Activity is the wearable signal that survives the
model, not the wearable block as a whole.

> **Reading the coefficients honestly.** The `ColumnTransformer` leaves the columns on three
> different scales, so their coefficients are not interchangeable. Continuous and engineered-
> continuous features are standardized, so they compare as "risk points per standard
> deviation". The one-hot columns are 0/1 dummies and read as "shift relative to the omitted
> reference level", as do the passthrough binary flags (`family_history_heart_disease`,
> `sleep_deficit`, `sedentary`). The ordinals `stress_level` and `diet_quality_score` are
> imputed but **not** scaled, so theirs read as "risk points per point on the 1–10 scale" —
> multiply by their SD (≈ 2.3) before setting them beside a standardized coefficient. The
> engineered interaction and squared terms are also strongly collinear with the raw features
> they are built from, so a single raw coefficient (`age`, `bmi`) can come out negative while
> the feature's *total* effect is clearly positive. Coefficients describe the fitted surface,
> not isolated causal effects. Read them alongside the permutation table above rather than
> instead of it: collinearity distorts the two in opposite directions, and the EDA
> correlations are the cleanest read on how strong each raw factor is on its own.

---

## 📬 Author

**Roman Andreev**

*Applied Machine Learning Student*

🎓 *UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence*
