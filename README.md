# 🫀 Cardiovascular Risk Prediction

**A report for a non-technical audience**

Capstone project for the UC Berkeley Professional Certificate in Machine Learning and
Artificial Intelligence.

> 📎 Technical details — data preparation, models, metrics and results tables — are in the
> [Technical Appendix](APPENDIX.md). The full analysis is in [`capstone.ipynb`](capstone.ipynb).

---

## Contents

- [Executive Summary](#executive-summary)
- [The Problem](#the-problem) — why this question matters
- [The Machine Learning Task](#the-machine-learning-task) — what we have and what we want
- [Results](#results) — how well the models performed
- [Which Factors Matter Most](#which-factors-matter-most) — what drives the risk
- [Limitations](#limitations) — what this project does *not* show
- [Potential Clinical Use](#potential-clinical-use) — how it could be used
- [Stakeholders and Potential Value](#stakeholders-and-potential-value) — who benefits
- [Recommended Actions](#recommended-actions) and [Next Steps](#next-steps)
- [Conclusion](#conclusion)

---

## Executive Summary

Cardiovascular disease is often preventable when risk is identified early. However,
healthcare teams have limited time and cannot investigate every patient in depth. This
project explored whether routinely collected health measurements, lifestyle information, and
wearable-device data could help identify patients who may benefit from earlier clinical
follow-up.

The analysis used **5,500 patient records** and answered two related questions: how high a
patient's cardiovascular risk is on a **0 to 100** scale, and whether a patient belongs in the
**Low, Medium, or High** risk group.

Risk scores were reproduced with high accuracy, and most patients were placed in the
appropriate risk group. In particular, **98% of High-risk patients** in the test data were
correctly identified.

The analysis also found that **blood pressure** was by far the strongest of the measured
values, followed by cholesterol, BMI, and age, while **smoking** was the strongest of the
yes/no factors: current smokers averaged about 58 risk points against 31 for never-smokers.
Among factors that patients can potentially modify, not smoking carried the most weight,
followed by physical activity, daily step count, and diet quality — and of those three,
physical activity was the one the models relied on most.

However, these results **should not be interpreted as clinical validation**. The dataset
contains a calculated cardiovascular risk score rather than observed outcomes such as heart
attacks or strokes. The essential next step is therefore validation using datasets with real
cardiovascular outcomes.

---

## The Problem

The central question of this project was:

> **Can we predict a patient's cardiovascular risk from routine health measurements, and
> identify which clinical, lifestyle, and wearable-device factors drive that risk?**

Clinicians often see more patients than they can investigate in depth. This creates a
practical triage problem: using information already collected during a routine check-up, can
we identify which patients may deserve earlier attention?

The intended use is **not automated diagnosis**. Instead, a future validated approach could
support a primary-care or population-health team in deciding which patients should be reviewed
sooner rather than waiting until their next routine visit.

---

## The Machine Learning Task

In machine-learning terms this is a **supervised learning** problem: we have a set of
historical patient records where both the health information *and* the risk answer are known,
and we ask a model to learn the relationship between them so it can produce the answer for a
new patient.

### What we have — the inputs

Each patient record contains **14 pieces of routinely collected information**, grouped into
the three categories the project's question asks about:

| Category | The 14 inputs |
|---|---|
| Clinical & history | Systolic and diastolic blood pressure, cholesterol, BMI, age, family history of heart disease |
| Lifestyle | Smoking status, alcohol consumption, diet quality, stress level |
| Wearable / activity tracking | Resting heart rate, daily step count, physical activity hours, sleep hours |

Resting heart rate and sleep are counted with the wearable measurements because that is how an
activity tracker supplies them.

These variables represent information that could plausibly be available from routine medical
care, patient questionnaires, or wearable activity trackers. There were **5,500 records** in
total, with no missing values.

Before modeling, these 14 raw measurements were expanded into a richer set of 38 descriptive
quantities — for example, clinically meaningful blood-pressure and BMI bands, and
combinations such as age together with blood pressure. This step encodes medical knowledge
that a raw number alone does not carry: a blood pressure of 145 is not simply "a bit more than
135", it crosses a recognized clinical threshold.

### What we want — the outputs

The project produced **two answers for every patient**, because the same underlying risk is
useful in two different forms:

| Task | Question answered | Output | Type of problem |
|---|---|---|---|
| **Risk score** | *How high is this patient's risk?* | A number from **0 to 100** | Regression |
| **Risk group** | *Which band does this patient fall into?* | **Low**, **Medium**, or **High** | Classification |

![Risk score distribution and patients per risk category](images/target_analysis.png)

*Left: how the 0–100 risk scores are spread across the 5,500 patients. Right: how many
patients fall into each of the three risk groups.*

The score is the more precise answer and is useful for ranking patients against each other.
The group is the more actionable answer, because a clinical workflow acts on categories —
who gets reviewed first — rather than on a decimal.

Alongside these two answers, the project also aimed to produce a third, equally important
output: **an explanation of which factors drive the prediction**, so that the result is not an
unexplained number.

### How we checked the answers

The records were split so that **80% (4,400 patients) were used to teach the models** and the
remaining **20% (1,100 patients) were held back and never seen during training**. Every result
reported below comes from that held-back group, which is the closest available stand-in for
"new patients the model has never encountered".

Several different model families were compared for each of the two tasks, and the winner was
chosen on the training data alone before being measured once on the held-back patients.

---

## Results

### Risk scores were estimated accurately

Predicted risk scores were typically within a few points of the calculated risk score on the
0–100 scale, and roughly **88% of patients** were within 5 points. The relationships behind
the risk score were therefore reproduced very closely.

### Most patients were assigned to the correct risk group

Approximately **95% of patients** were placed in the correct Low, Medium, or High risk
category. Importantly, this held across all three groups rather than being driven only by the
most common category.

### High-risk patients were rarely missed

Of 283 High-risk patients in the test data, **277 (≈98%)** were correctly identified.

![Predicted risk group against actual risk group](images/tuned_confusion_matrix.png)

*Each row is a patient's actual risk group and each column the group the model predicted, so
the diagonal counts the patients placed correctly. The two corner cells — Low predicted as
High, or High predicted as Low — are both zero.*

The six High-risk patients who were missed were classified as **Medium** risk, not Low risk.
In addition, **no patient was incorrectly moved by more than one risk category**.

This is particularly relevant for a triage application, because missing a genuinely High-risk
patient is potentially more consequential than requesting an additional review for someone
whose true risk is lower.

---

## Which Factors Matter Most

The analysis consistently identified **blood pressure** as the strongest of the measured
values associated with cardiovascular risk, and **smoking** as the strongest of the yes/no
factors. Because those two kinds of information are not measured on the same scale, they rank
separately:

> **Measured on a scale:** blood pressure ≫ cholesterol > BMI ≈ age > diet quality ≈ physical
> activity > daily steps > resting heart rate
>
> **Yes or no:** smoking — the largest single gap in the whole dataset, about 58 risk points
> on average for current smokers against 31 for never-smokers — then family history, worth
> roughly 9 points

![Risk score against four of the strongest measurements](images/drivers_vs_risk_score.png)

*Each dot is one patient. The upward trend against blood pressure is the steepest and
tightest of the four, which is what "strongest predictor" means here. Diastolic blood
pressure ranks among the strongest too, but is left out of the picture because it moves almost
in lockstep with the systolic reading shown here.*

This result is reassuring, because the strongest signals broadly agree with established
cardiovascular knowledge rather than depending on unexpected patterns in the data.

### Factors that patients can potentially change

Some cardiovascular risk factors cannot be changed — for example **age** and **family
history**. Others are potentially modifiable.

The analysis found that greater **physical activity**, higher **daily step counts**, and
better **diet quality** were associated with lower calculated cardiovascular risk. Diet
quality and physical activity are almost tied when each is measured on its own — which is why
they appear together in the ranking above — but when the models are asked which information
they actually depend on, physical activity comes out ahead, and it carries the largest
protective weight of any measured-on-a-scale factor in the risk-group model. Not smoking
counts for more still, but that is a yes/no answer rather than a dial a patient can turn
gradually.

This is important from a patient-care perspective, because these factors may provide useful
targets for lifestyle counseling. However, the current analysis demonstrates **association,
not causation**. It does not prove that increasing activity or improving diet will directly
cause the calculated risk score or real cardiovascular risk to fall.

---

## Limitations

**These results are not clinical validation.**

The target risk score in this dataset is a *calculated* score, not an observed cardiovascular
outcome. The dataset does not establish whether individual patients later experienced a heart
attack, a stroke, or another cardiovascular event.

The analysis therefore primarily demonstrates that the relationships behind the calculated
risk score can be reproduced — an easier problem than predicting real cardiovascular disease.
Consequently, figures such as *95% correct risk classification* or *98% High-risk detection*
should **not** be presented as evidence that the same performance would be achieved in a real
clinical environment.

What remains useful is the **relative picture**: which factors appear most important, and how
their importance compares.

---

## Potential Clinical Use

If validated on real patient outcomes, this type of approach could eventually serve as a
decision-support and triage tool. A clinician-facing system could display:

- Predicted risk score
- Risk category
- Prediction uncertainty
- Main factors contributing to the patient's risk

A High-risk result could then prompt earlier clinician review. The system should **not**
independently diagnose cardiovascular disease or clear a patient without clinical review.
Final decisions should remain with qualified healthcare professionals.

---

## Stakeholders and Potential Value

The potential value of this work is not simply producing another cardiovascular risk score.
Its broader value is helping healthcare teams decide which patients may need attention first,
why they may be at higher risk, and which potentially modifiable factors could be discussed
during follow-up.

Because this work has not yet been validated against observed cardiovascular events, the
benefits described below should be considered **potential** benefits rather than demonstrated
clinical or financial outcomes.

### Primary-care teams and clinicians

Primary-care teams are the most direct potential users of this approach. Clinicians often
manage large patient populations with limited time for additional follow-up. Validated risk
stratification could help organize patients according to predicted need:

- **High risk** — prioritize for earlier clinician review
- **Medium risk** — consider for additional review, particularly near decision thresholds
- **Low risk** — generally remain in routine follow-up, subject to clinical judgment

More than a risk category could be provided: a clinician-facing system could show the
predicted score together with the main contributing factors, such as blood pressure,
cholesterol, BMI, or physical activity. The potential benefit is better prioritization and more
interpretable decision support — not automated diagnosis.

### Population-health teams and healthcare organizations

Instead of reviewing thousands of patients individually, a population-health team could
potentially identify groups with higher predicted risk, prioritize limited follow-up capacity,
target preventive programs more efficiently, examine which risk factors are most common in a
high-risk population, and track changes in risk patterns over time.

The central organizational value is more targeted allocation of preventive-care resources.
This does not yet demonstrate reduced healthcare costs or fewer cardiovascular events; those
outcomes would require prospective clinical evaluation.

### Patients

For patients, the potential benefit is not simply being told that their risk is Low, Medium,
or High. A more useful system could explain which factors contributed most strongly to the
result, and distinguish between factors that cannot be changed and those that may be
modifiable:

- **Non-modifiable** — age, family history
- **Potentially modifiable** — physical activity, daily step count, diet quality,
  blood-pressure management, smoking status

This could support a more focused conversation between the patient and clinician about
prevention and lifestyle. However, the current study identifies associations, not causal
effects.

### Digital-health and wearable-technology organizations

The inclusion of daily step counts and physical-activity information creates a potential use
case for digital-health research. A relevant future question is:

> Does wearable-device data improve cardiovascular risk prediction beyond standard clinical
> variables such as blood pressure, cholesterol, BMI, and age?

The current project shows that activity and step-count variables carry predictive information
within this dataset, but it does not yet establish their incremental clinical value.

### Researchers

Researchers may use this work as a foundation for several follow-up questions:

- Does the approach generalize to cohorts with observed cardiovascular events?
- Do wearable and lifestyle variables improve prediction beyond established clinical factors?
- Do changes in modifiable factors correspond to changes in future cardiovascular outcomes?
- How stable is performance across age, sex, demographic, and clinical subgroups?
- What decision threshold best balances High-risk detection against available follow-up
  capacity?

The most important research priority remains **external validation using real cardiovascular
outcomes**.

### Potential operational and economic value

Validated risk stratification could potentially improve resource allocation by directing
limited follow-up capacity toward patients with greater predicted risk. The proposed pathway
is:

> risk stratification → more targeted follow-up → earlier preventive attention → potentially
> better outcomes and more efficient use of clinical resources

The final steps in this pathway have not been demonstrated by the current study. It would
therefore be inappropriate to claim at this stage that this work reduces costs, prevents
cardiovascular events, or improves patient outcomes.

### Summary of stakeholder value

| Stakeholder | Potential value |
|---|---|
| Clinicians | Better patient prioritization and interpretable risk information |
| Primary-care teams | More efficient use of limited follow-up capacity |
| Population-health teams | Risk stratification across large patient populations |
| Healthcare organizations | More targeted preventive-care resources |
| Patients | Clearer discussion of risk and potentially modifiable factors |
| Digital-health / wearable organizations | Evaluation of activity data as an additional predictive signal |

The strongest near-term use case is therefore a **clinician-support triage system** that helps
a primary-care or population-health team identify which patients may need earlier attention,
while leaving diagnosis and treatment decisions with healthcare professionals.

---

## Recommended Actions

**Treat this as a triage concept, not a diagnostic system.** It should be viewed as a way to
prioritize patients for review rather than to make autonomous clinical decisions.

**Pay particular attention to the Medium-risk group.** Most errors occur near the boundaries
between Low/Medium and Medium/High risk, so patients close to these thresholds may benefit
most from human review.

**Prioritize blood-pressure management.** Blood pressure was the dominant risk signal in the
dataset and should therefore receive particular attention in follow-up.

**Focus lifestyle counseling on actionable factors.** Smoking status was the strongest
modifiable factor by a wide margin, followed by physical activity, daily steps, and diet
quality. Wearable-device information such as daily step counts may provide useful additional
signal.

---

## Next Steps

**Validate on real cardiovascular outcomes.** This is the most important next step. The
analysis should be repeated using a cohort containing observed cardiac events (for example,
appropriate Framingham or MIMIC data). Only then can real-world predictive performance be
assessed.

**Adjust sensitivity to clinical capacity.** Future work can be configured to identify more
High-risk patients, but greater sensitivity also generates more patients requiring follow-up.
The appropriate balance should reflect the clinic's available resources and the clinical cost
of missed High-risk cases.

**Prospectively investigate modifiable factors.** Future research should examine whether
interventions involving activity, daily steps, sleep, or diet actually lead to meaningful
reductions in cardiovascular risk — moving from identifying correlations toward evidence that
can support care recommendations.

**Develop a clinician-facing interface.** A useful interface should not present a single
unexplained number. It should show the predicted score, its uncertainty, the risk category, and
the major contributing factors together, so clinicians can understand and critically evaluate
the output.

---

## Conclusion

This project shows that routine clinical measurements, lifestyle information, and
wearable-device data contain a strong signal related to the calculated cardiovascular risk
score. The analysis found that:

- Risk scores could be reproduced with relatively small error.
- Approximately **95%** of patients were assigned to the correct risk category.
- Approximately **98%** of High-risk patients were identified.
- **Blood pressure** was by far the strongest of the measured values.
- **Smoking** was the strongest modifiable factor, ahead of physical activity, daily steps,
  and diet quality.

The most important conclusion, however, is not that this is ready for clinical use. It should
be considered a **promising triage concept that now requires validation against real
cardiovascular outcomes**.

The long-term goal is not to replace clinical judgment, but to help healthcare professionals
identify which patients may need their attention first.

---

## 📬 Author

**Roman Andreev**

*Applied Machine Learning Student*

🎓 *UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence*
