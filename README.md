# 🫀 Predicting Cardiovascular Risk from Patient Health Indicators

Capstone project for the Berkeley Professional Certificate in Machine Learning and
Artificial Intelligence.

📓 **Full technical analysis: [`capstone.ipynb`](capstone.ipynb)** — data audit → cleaning →
exploratory analysis → feature engineering → baseline models → model tuning → model
selection.

---

## ❓ The Problem

> **Can we predict a patient's cardiovascular risk from routine health measurements, and
> identify which clinical, lifestyle, and wearable-device factors drive that risk?**

Cardiovascular disease is largely preventable when it is caught early, but clinicians see
far more patients than they can investigate in depth. The practical question is one of
**triage**: given the measurements already collected at a normal check-up — blood pressure,
cholesterol, BMI, plus lifestyle and activity-tracker data — which patients should be pulled
forward for early intervention and lifestyle counselling, before an adverse cardiac event?

**Who would use this:** a primary-care team or population-health group deciding where to
spend limited follow-up capacity.

**What decision it changes:** which patients get a call back this month rather than at their
next annual visit.

The analysis answers this two ways: predicting a patient's **risk score** (a 0–100 number)
and sorting patients into **Low / Medium / High** risk bands.

---

## 🔑 What We Found

**1. Routine measurements predict risk very accurately.**
The risk-score model's predictions land within **±3.3 points** of the true score on a 0–100
scale, and **88% of patients** are predicted within 5 points. The Low/Medium/High model puts
**95% of patients in the correct band** — and it is equally reliable across all three bands,
not just the common ones.

**2. The model catches the patients who matter most.**
It correctly flags **98% of genuinely high-risk patients** (277 of 283). This is the number
that counts for a triage tool: missing a high-risk patient is far more costly than
double-checking a healthy one.

**3. When it is wrong, it is wrong safely.**
**No patient is ever misplaced by more than one risk band.** Every one of the 50 errors (out
of 1,100 patients tested) is between neighbouring bands — not one high-risk patient was ever
labelled low-risk. The six high-risk patients the model did miss were all labelled *Medium*,
so they still reach follow-up rather than being cleared.

**4. Blood pressure is the single strongest signal — by a wide margin.**
Blood pressure alone accounts for roughly **two-thirds of the difference** between the risk
bands. Cholesterol, body-mass index, and age follow. This is reassuring rather than
surprising: it means the model has learned established cardiology, not a statistical quirk.

**5. The factors patients can actually change are the strongest protective ones.**
Physical activity, daily step count, and diet quality all pull risk **down**, and physical
activity is the most influential lifestyle factor in the model. Unlike age or family history,
these are levers a patient can pull — which is where counselling effort pays off.

**6. A simple model beat every complicated one.**
Twelve models were tested, including several sophisticated ones. None of them beat
straightforward, classical statistical methods. That is good news for deployment: the winning
model is one a clinician can read and audit — it shows exactly how much each factor
contributed to a patient's score — and it retrains in under a second.

**7. Careful inspection beat sophisticated tuning.**
The largest single improvement came not from advanced modelling but from noticing that the
model was assigning *impossible negative risk scores* to the healthiest patients. Constraining
predictions to the valid 0–100 range improved accuracy more than the entire automated search
over model settings did.

---

## ✅ Recommended Actions

1. **Use this as a triage aid, not a diagnosis.** Let it rank patients for clinician review;
   never let it clear a patient on its own. Every prediction should reach a clinician with its
   ±5-point uncertainty and the factors that drove it.
2. **Treat the Medium band as the review queue.** Errors concentrate almost entirely at the
   Low/Medium and Medium/High boundaries. Patients near a threshold deserve a human look;
   patients deep in the Low band rarely need one.
3. **Prioritise blood-pressure management in follow-up.** It is the dominant driver in the
   data by a wide margin, so it is where intervention has the most leverage per patient.
4. **Point lifestyle counselling at activity and diet.** These are the strongest *modifiable*
   protective factors the analysis identified. Step counts from wearables are useful here —
   they carry real predictive signal, not just engagement value.
5. **Do not deploy clinically on the strength of these numbers alone.** See the caveat below —
   validation on real cardiac outcomes must come first.

---

## ⚠️ Important Caveat

**These accuracy figures should not be read as clinical validation.** The risk score in this
dataset is a *calculated* score, not an observed cardiac outcome — no patient in it was
actually followed to see whether they had a heart attack. The models are therefore very good
at reproducing the formula behind that score, which is an easier task than predicting real
disease.

What remains trustworthy is the **relative** picture: which factors matter most, how they rank
against each other, and which modelling approaches work best. What should *not* be quoted is
the absolute accuracy as evidence of real-world clinical performance.

---

## 🚀 Next Steps

1. **Validate on real outcomes — the essential next step.** Refit the analysis on a cohort
   with observed cardiac events (e.g. the Framingham or MIMIC datasets) to establish honest,
   deployable performance. Everything else is secondary to this.
2. **Tune the sensitivity dial to match follow-up capacity.** The model can be made more or
   less cautious about flagging High risk. That trade-off — catching more high-risk patients
   versus generating more follow-ups than the clinic can handle — is an operational decision
   the team should set deliberately.
3. **Test the modifiable factors prospectively.** Activity, steps, and sleep are what patients
   control. A study measuring whether risk scores actually fall after a lifestyle intervention
   would turn a correlation into a care recommendation.
4. **Build the clinician-facing view.** Show the predicted score, its error band, and the top
   contributing factors together — a bare number invites either over-trust or dismissal.

---
---

# 📎 Technical Appendix

Everything below documents the analysis in full. The complete work is in
[`capstone.ipynb`](capstone.ipynb).

## 📂 Dataset

**Source:** [Heart Risk Progression Dataset](https://www.kaggle.com/datasets/vishardmehta/heart-risk-progression-dataset/data)
by *vishardmehta* on Kaggle.

- 5,500 patient records · 14 input features · no missing values
- Two targets: continuous `heart_disease_risk_score` (0–100) and its `risk_category` binning

Features span **demographics & body** (age, BMI), **cardiovascular measurements** (systolic
and diastolic blood pressure, cholesterol, resting heart rate), **lifestyle** (smoking status,
daily steps, physical activity, sleep, alcohol, diet quality, stress level), and **history**
(family history of heart disease).

> **Provenance.** This is a modelled/synthetic dataset: `heart_disease_risk_score` is a
> derived score rather than an observed clinical outcome, and `risk_category` bins it
> deterministically (Low < 25 ≤ Medium < 55 ≤ High). Because the target is generated from the
> features, models score very high (R² ≈ 0.98) — this reflects recovery of the underlying
> scoring pattern, not real-world predictive difficulty.

⚠️ **Leakage control.** The two targets are the same quantity, so both targets *and*
`Patient_ID` are dropped from the feature matrix.

---

## 📊 Exploratory Data Analysis

- Blood pressure is the strongest signal: systolic (r ≈ 0.90) and diastolic (r ≈ 0.81).
- Cholesterol (r ≈ 0.85), BMI (r ≈ 0.71), and age (r ≈ 0.69) follow.
- Protective factors correlate negatively: diet quality (r ≈ −0.53), physical activity
  (r ≈ −0.52), daily steps (r ≈ −0.48).
- `risk_category` is moderately imbalanced (Medium 2,244 · Low 1,838 · High 1,418), which
  drives the choice of evaluation metric below.

### Statistical testing

With n = 5,500, essentially every association clears p < 0.05, so the notebook reports
**effect sizes** alongside the tests — that is the number that says whether a factor matters:

| Test | Comparison | Effect size | Reading |
|---|---|---|---|
| Pearson *r* + 95% CI | Systolic BP vs risk score | r = 0.901, CI [0.896, 0.906] | Tightly pinned down — not sampling noise |
| One-way ANOVA | Systolic BP across Low/Med/High | η² = 0.68 | BP alone explains 68% of category variance |
| Chi-square | Smoking status vs risk category | Cramér's V = 0.28 | Genuine but moderate association |
| Welch t-test | Family history vs none | Cohen's d = 0.38 | p ≈ 10⁻³¹ yet only a small-to-moderate shift |

Family history is the cautionary case: an overwhelming p-value that reflects sample size, not
clinical importance. The ranking by effect size — blood pressure ≫ cholesterol > BMI ≈ age >
diet quality ≈ physical activity > smoking > family history — is the same ordering the fitted
models recover independently, which cross-checks both.

---

## 🛠️ Data Preparation

### Data cleaning

- Verified no missing values and no duplicate patients; all values clinically plausible.
- Encoded `risk_category` into ordered labels (Low → 0, Medium → 1, High → 2).
- Train/test split performed before evaluation (stratified for classification).

### Feature engineering

24 clinically-motivated features derived from the raw measurements. Every one is a **pure
function of the input columns (never the target)**, so it is leakage-safe and computed
identically at train and inference time via `engineer_features`.

- **Blood pressure** — `pulse_pressure`, `mean_arterial_pressure`, AHA-based `bp_category`.
- **Clinical bins** — `bmi_category` (WHO), `cholesterol_category`, `age_group`,
  `activity_level`, `alcohol_category`, capturing thresholds that raw values miss.
- **Lifestyle indicators** — `sleep_deficit`, `sedentary`, `healthy_lifestyle_score`,
  `risk_factor_count`, `lifestyle_index`.
- **Ratios & interactions** — `stress_sleep_ratio`, `stress_activity_ratio` (divide-by-zero
  guarded to NaN for the imputer — 417 patients report 0 activity hours), plus `age_bmi`,
  `age_systolic_bp`, `stress_sleep`, `stress_activity`.
- **Nonlinear / log transforms** — `age_squared`, `bmi_squared`, `cholesterol_squared`,
  `log_alcohol`, `log_daily_steps`.

### Preprocessing

`StandardScaler` for continuous features · `OneHotEncoder` for categoricals · median
imputation for the guarded ratios — all inside a scikit-learn `Pipeline` + `ColumnTransformer`
so every transformer fits on training data only.

---

## 🤖 Models Evaluated

Untuned `LinearRegression` and balanced `LogisticRegression` set the baseline for each track.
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
- **1,095 model fits across 12 candidates**, ~41 s total.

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
| Decision Tree | 0.9263 | 0.9410 | 5.875 | 4.491 | `max_depth=12, min_samples_leaf=10` |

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
picked `alpha=1` and Lasso `alpha=0.001` — the weakest penalties on offer — so
cross-validation effectively asked for *no* regularization. With 4,400 training rows against
~50 encoded columns there is little to over-fit, and the tie resolves to the simplest
candidate.

The flexible models are strictly *worse*: Random Forest (R² 0.966), KNN (0.943) and a pruned
Decision Tree (0.941) all lose, and the forest costs ~21 s of search against 0.7 s. Trees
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

L1-penalised Logistic Regression lifts macro F1 from the baseline **0.949 → 0.956** and
balanced accuracy from **0.951 → 0.958**. The L1 penalty also zeroes **55%** of the encoded
coefficients, so the tuned model is *simpler* than the untuned baseline as well as better. A
linear-kernel SVM is a statistical tie at 0.954 — and the fact that the SVM grid chose
`kernel="linear"` over RBF independently confirms the regression track's verdict that the
structure here is linear.

### 4. No patient is ever misdiagnosed by more than one band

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

![Model coefficients](images/model_coefficients.png)

The engineered interaction and nonlinear terms rank at the top of both models —
`age_systolic_bp` (age × systolic BP) is the largest positive coefficient in the regression,
followed by `family_history_heart_disease`, `age_bmi`, `bmi_squared` and
`cholesterol_squared`. The models lean on these *combinations* more than on any single raw
measurement, matching clinical intuition: risk compounds when age, pressure and body mass rise
together rather than adding up independently.

Elevated blood pressure, cholesterol, BMI and age push risk up; smoking and family history add
substantially; physical activity and diet quality pull it down. The **wearable-device** signals
are the strongest *modifiable* protective factors — physical activity carries the largest
negative weight of any lifestyle variable in the classifier.

> **Reading the coefficients honestly.** Continuous features are standardized inside the
> pipeline, so their coefficients compare as "risk points per standard deviation"; the one-hot
> columns are 0/1 dummies and read as "shift relative to the omitted reference level". The
> engineered interaction and squared terms are also strongly collinear with the raw features
> they are built from, so a single raw coefficient (`age`, `bmi`) can come out negative while
> the feature's *total* effect is clearly positive. Coefficients describe the fitted surface,
> not isolated causal effects — permutation importance is the safer read on which inputs
> matter.

---

## 📬 Author

**Roman Andreev**

*Applied Machine Learning Student*

🎓 *UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence*
