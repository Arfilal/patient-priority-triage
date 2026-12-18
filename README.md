# 🏥 Patient Priority Triage Classification

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Multi--class-189AB4)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
[![Looker Studio](https://img.shields.io/badge/Dashboard-Looker%20Studio-4285F4?logo=looker&logoColor=white)](https://datastudio.google.com/reporting/051c0c03-1d32-45d4-b475-c29488c96e54)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end data analysis and machine-learning project that predicts a patient's **triage priority** (`green`, `yellow`, `orange`, `red`) from clinical and demographic features, with a deliberate focus on **recall for emergency classes (`orange` and `red`)**, because in triage a missed emergency is far costlier than a false alarm.

[![Interactive dashboard](images/looker_dashboard.png)](https://datastudio.google.com/reporting/051c0c03-1d32-45d4-b475-c29488c96e54)

👉 **[Open the interactive Looker Studio dashboard](https://datastudio.google.com/reporting/051c0c03-1d32-45d4-b475-c29488c96e54)**

---

## 📌 Highlights

- Cleaned and profiled **6,962 records / 16 features**; separated 410 rows with a missing target to avoid label leakage.
- Handled extreme **class imbalance (44 : 1)** with class weighting instead of synthetic oversampling.
- Engineered 3 clinically motivated features: `bmi_category`, `bp_category`, `comorbidity_score`.
- Leakage-safe **scikit-learn `Pipeline`** (imputation → scaling → one-hot encoding).
- Compared Logistic Regression, Random Forest and XGBoost using **5-fold stratified CV**, then evaluated once on a held-out test set.
- Ran **sanity checks** (label-shuffle test, feature ablation, shallow decision tree) and documented a critical dataset caveat (see below).

---

## 📊 Exploratory Data Analysis

### Severe class imbalance
Only 2.0% of patients are `red` and 5.3% are `orange`. A model that always predicts `yellow` is already 86% accurate, so accuracy alone is misleading; I use Macro-F1 and per-class recall.

![Class distribution](images/eda_class_distribution.png)

### What separates emergency from non-emergency patients?
Emergency patients (`orange` + `red`) are **younger** (mean 44 vs 59 years, Cohen's d = −1.37), have **lower BMI** (20.9 vs 28.1), **higher cholesterol** (210 vs 183) and **higher blood pressure** (122 vs 110). High plasma glucose (> 150) specifically characterises the `green` class rather than emergencies.

![Effect size](images/eda_effect_size_numeric.png)

Chest-pain types 3 and 4 show emergency rates of 37% and 29%, against 7.2% overall.

![Emergency rate by category](images/eda_emergency_rate_categorical.png)

<details>
<summary>More EDA figures</summary>

![Top features by triage](images/eda_top_features_by_triage.png)
![Correlation](images/eda_correlation.png)
![Engineered features](images/fe_new_features.png)

</details>

---

## 🤖 Modeling & Results

| Model | Imbalance handling | Test Accuracy | Macro-F1 | Recall `orange` | Recall `red` |
|---|---|---|---|---|---|
| **XGBoost** (selected via CV) | balanced sample weights | 1.000 | 1.000 | 1.000 | 1.000 |
| Random Forest | `balanced_subsample` | 1.000 | 1.000 | 1.000 | 1.000 |
| Logistic Regression | `balanced` | 0.949 | 0.861 | 0.957 | 1.000 |

Model selection used 5-fold stratified CV on the training set only, with the score `0.5 × Macro-F1 + 0.5 × mean(Recall orange, Recall red)`. The test set (1,311 patients, only 26 `red`) was used once for final evaluation.

![Confusion matrices](images/confusion_matrices.png)
![Recall per class](images/recall_per_class.png)
![Permutation importance](images/feature_importance_permutation.png)

Most influential features (permutation importance): `age`, `bmi`, `plasma_glucose`, `blood_pressure`, then `chest_pain_type`.

---

## ⚠️ Critical Notes: Why a Perfect Score Is *Not* a Clinical Claim

Near-perfect scores are unusual for real clinical data, so I investigated instead of reporting them at face value:

| Check | Result | Interpretation |
|---|---|---|
| **Label-shuffle test** | Macro-F1 drops from 0.995 to **0.231** | No data leakage from the pipeline |
| **Feature ablation** | Removing `age` → 0.614, `plasma_glucose` → 0.765, `chest_pain_type` → 0.901 | A small set of features carries the signal |
| **Shallow decision tree** | Depth 6 already reaches Macro-F1 ≈ 0.975 | Labels follow readable rules |

**Conclusion:** the `triage` labels appear to be **rule-based / synthetically generated** (e.g., glucose > 150 → `green`; young age + low BMI + lower blood pressure → `red`/`orange`). Supporting evidence: patients with `hypertension` or `heart_disease` are almost never labelled emergency (0.4% and 0%), which contradicts clinical logic, and several columns look merged from different sources (integer vs decimal BMI, a near-constant `diabetes_pedigree`).

The models therefore mostly **reconstruct the labelling rule**, rather than learn medicine. These results **must not be interpreted as real-world triage performance**. Other limitations: only 129 `red` patients in total, and no external validation.

**Next steps:** validate on real emergency-department data (e.g., MIMIC-IV-ED), calibrate probabilities, tune the decision threshold for emergency recall, and quantify false-negative vs false-positive costs.

---

## 🛠️ Methodology

1. **Cleaning:** dropped the unnamed index column (non-unique), checked duplicates, set aside rows with missing target, clipped physiologically impossible BMI values, kept `Unknown` smoking status as its own category, imputed the single missing `gender`.
2. **Outliers:** IQR and clinical-plausibility checks; clinically plausible extremes were kept because they can be emergency signals.
3. **Feature engineering:** BMI category (WHO), blood-pressure category (including *low*), comorbidity score (0–5).
4. **Preprocessing:** `ColumnTransformer` with median imputation + standard scaling, mode imputation, one-hot encoding, all fitted inside CV folds.
5. **Evaluation:** Accuracy, Macro/Weighted F1, confusion matrix, per-class recall (focus on `orange` and `red`), permutation importance on the test set.

---

## 📁 Repository Structure

```
patient-priority-triage/
├── data/
│   ├── Patient Priority.csv            # raw data
│   ├── patient_priority_cleaned.csv    # cleaned data used by the dashboard
│   └── patient_priority_unlabeled.csv  # 410 rows with missing target
├── notebooks/
│   └── patient_priority_triage.ipynb   # full analysis
├── images/                             # figures used in this README
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 🚀 How to Run

```bash
git clone https://github.com/<your-username>/patient-priority-triage.git
cd patient-priority-triage
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/patient_priority_triage.ipynb
```

Run the notebook from inside `notebooks/`; paths are relative (`../data`, `../images`).

## 👤 Author

**Arfilal Faiznadi**: Data Analyst / Data Scientist
[LinkedIn](https://www.linkedin.com/in/arfilal-faiznadi-059a40339/) · [Email](mailto:arfilalfaiznadi04@gmail.com)

*Dataset source: add the original source and license here before publishing.*
