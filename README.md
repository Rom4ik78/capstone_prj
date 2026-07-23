# 🫀 Predicting Cardiovascular Risk from Patient Health Indicators

This is capstone project of the Berkeley Professional Certificate in Machine Learning and Artificial Intelligence.


## ❓ Research Question

> **Can machine learning models accurately predict cardiovascular disease risk, and
> identify the most influential clinical, lifestyle, and wearable-device factors
> associated with cardiovascular disease?**

---

## 🎯 Business Objective

Using routine patient health indicators (blood pressure, cholesterol, BMI, lifestyle
habits, and family history), the goal is to estimate a patient's cardiovascular risk.
The dataset supports **two complementary target tracks**:

- **Regression** — predict the continuous `heart_disease_risk_score` (0–100).
- **Classification** — predict the `risk_category` (**Low / Medium / High**).

Reliable risk estimation helps clinicians prioritize patients for early intervention
and lifestyle counseling before an adverse cardiac event occurs.

---

## 📂 Dataset

**Source:** [Heart Risk Progression Dataset](https://www.kaggle.com/datasets/vishardmehta/heart-risk-progression-dataset/data)
by *vishardmehta* on Kaggle.

The dataset contains patient records with health measurements and lifestyle indicators,
along with a pre-computed continuous `heart_disease_risk_score` and its `risk_category`
binning.

> **Note on provenance:** this is a modeled/synthetic risk dataset — the
> `heart_disease_risk_score` is a derived score rather than an observed clinical outcome,
> and `risk_category` bins it deterministically (Low < 25 ≤ Medium < 55 ≤ High). Because
> the target is generated from the features, baseline models score very high (R² ≈ 0.98);
> this reflects the models recovering the underlying scoring pattern, not real-world
> predictive difficulty, and should be read with that context.

Dataset Characteristics

- 5,500 observations
- 14 input features
- 2 target variables (one continuous, one categorical — the category bins the score)
- No missing values

Features include:

- **Demographics & body** (age, bmi)
- **Cardiovascular measurements** (systolic_bp, diastolic_bp, cholesterol_mg_dl, resting_heart_rate)
- **Lifestyle** (smoking_status, daily_steps, physical_activity_hours_per_week, sleep_hours, alcohol_units_per_week, diet_quality_score, stress_level)
- **History** (family_history_heart_disease)

⚠️ The two targets are the same quantity — `risk_category` is a clean binning of
`heart_disease_risk_score` (Low < 25 ≤ Medium < 55 ≤ High), so both targets and
`Patient_ID` are dropped from the feature matrix to prevent leakage.

---

## 📊 Exploratory Data Analysis

Key observations:

- Blood pressure is the strongest signal: `systolic_bp` (r ≈ 0.90) and `diastolic_bp` (r ≈ 0.81) correlate most with the risk score.
- `cholesterol_mg_dl` (r ≈ 0.85), `bmi` (r ≈ 0.71), and `age` (r ≈ 0.69) are also strongly predictive.
- Protective factors show clear negative correlation: `diet_quality_score` (r ≈ −0.53), `physical_activity_hours_per_week` (r ≈ −0.52), and `daily_steps` (r ≈ −0.48).
- The `risk_category` target is moderately imbalanced (Medium 2,244 · Low 1,838 · High 1,418).

Evaluation therefore reports not only Accuracy but also Balanced Accuracy and
macro-averaged F1 to account for the class imbalance.

---

## 🛠️ Data Preparation

### Data Cleaning

- Verified no missing values and no duplicate patients.
- Confirmed all values are clinically plausible.
- Encoded `risk_category` into ordered labels (Low → 0, Medium → 1, High → 2).
- Performed train/test split before model evaluation (stratified for classification).

### Feature Engineering

24 clinically-motivated features are derived from the raw measurements. Every feature
is a **pure function of the input columns (never the target)**, so it is leakage-safe
and computed identically at train and inference time via `engineer_features`.

**Blood pressure**
`pulse_pressure`, `mean_arterial_pressure`, and an AHA-based `bp_category`
(Normal / Elevated / Stage 1 / Stage 2).

**Clinical bins**
`bmi_category` (WHO), `cholesterol_category`, `age_group`, `activity_level`, and
`alcohol_category` capture nonlinear thresholds that raw values miss.

**Lifestyle indicators**
`sleep_deficit`, `sedentary`, `healthy_lifestyle_score`, `risk_factor_count`, and a
composite `lifestyle_index`.

**Ratios & interactions**
`stress_sleep_ratio`, `stress_activity_ratio` (divide-by-zero guarded to NaN for the
imputer — 417 patients report 0 activity hours), plus `age_bmi`, `age_systolic_bp`,
`stress_sleep`, and `stress_activity`.

**Nonlinear / log transforms**
`age_squared`, `bmi_squared`, `cholesterol_squared`, `log_alcohol`, `log_daily_steps`.

### Preprocessing

- StandardScaler for continuous and engineered-continuous features.
- One-Hot Encoding for categorical variables (`smoking_status` and the engineered bins).
- Median imputation for the guarded ratio features.
- Scikit-Learn `Pipeline` + `ColumnTransformer` used so all encoding/scaling fits on
  the training split only — no data leakage.

---

## 🤖 Models Evaluated

Baseline models establish the reference point for each target track.

### Linear Regression (regression track)

Advantages:
- Fast training
- Interpretable coefficients
- Strong baseline on the continuous risk score

### Logistic Regression (classification track)

Advantages:
- Fast and interpretable
- `class_weight="balanced"` handles the Low/Medium/High imbalance
- Strong multiclass baseline

---

## 🔧 Hyperparameter Tuning (Future Work)

The current models are untuned baselines. Planned next steps are to compare tuned,
more expressive models against them using stratified cross-validation and grid/randomized
search over the following:

### Regression track
- **Ridge / Lasso / ElasticNet** — tune `alpha` (and `l1_ratio` for ElasticNet) to control regularization.
- **Decision Tree / Random Forest Regressor** — tune `max_depth`, `min_samples_leaf`, `n_estimators`.

### Classification track
- **Logistic Regression** — tune `C`, `penalty`, `class_weight`.
- **KNN** — tune `n_neighbors`, `weights`, `p`.
- **Decision Tree** — tune `max_depth`, `min_samples_leaf`, `criterion`, `ccp_alpha`.
- **SVM** — tune `kernel`, `C`, `gamma`.

Selection will optimize R² for regression and macro F1 / balanced accuracy for
classification, while weighing fit/predict time and interpretability for deployment.

---

## 📈 Evaluation Metrics

### Regression

- **RMSE / MAE** — average error magnitude on the 0–100 risk score.
- **R²** — proportion of variance explained.

### Classification

- **Accuracy** — overall correctness.
- **Balanced Accuracy** — average recall across classes (robust to imbalance).
- **Macro F1** — unweighted mean F1 across Low/Medium/High.

---

## 📊 Baseline Results

### Regression — `heart_disease_risk_score`

| Model | RMSE | MAE | R² |
|---------|-----:|-----:|-----:|
| Linear Regression | 3.537 | 2.809 | 0.9786 |

### Classification — `risk_category`

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---------|---------:|------------------:|---------:|
| Logistic Regression | 0.9482 | 0.9510 | 0.9490 |

---

## 📈 Business Interpretation

Both baselines are strong: the linear model explains ~98% of the variance in the risk
score, and the logistic model classifies Low/Medium/High patients with ~95% balanced
accuracy. This is expected given that `risk_category` is a deterministic binning of the
score and blood-pressure/cholesterol measurements carry most of the signal.

Because the models are linear, their coefficients remain interpretable — clinicians can
see that elevated systolic pressure, cholesterol, and BMI push risk up, while physical
activity and diet quality pull it down. These baselines set the bar that more complex
models (Decision Tree, KNN, SVM, regularized linear) must beat to justify their added
cost and reduced interpretability.

---

## 📬 Author

**Roman Andreev**

*Applied Machine Learning Student*

🎓 *UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence*
