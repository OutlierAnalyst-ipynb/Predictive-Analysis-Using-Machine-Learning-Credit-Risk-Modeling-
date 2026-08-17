# Predictive Analysis Using Machine Learning

A credit risk (loan default) prediction project that compares **Logistic Regression** and **Random Forest** classifiers on the Credit Risk dataset.

## Overview

Given an applicant's demographic and loan details, the model predicts the probability that they will default (`loan_status = 1`). The notebook walks through the full pipeline — cleaning, feature engineering, training two models, and evaluating them head-to-head.

## Project Structure

```
Predictive Analysis Using Machine Learning/
│
├── Code/
│   └── Predictive Analysis Using Machine Learning.ipynb
│
├── Dataset/
│   ├── Cleaned/
│   │   └── credit_risk_dataset.csv
│   └── clean_credit_risk.csv
│
├── PPT & Report/
│   ├── Predictive-Analysis-Using-Machine-Learning.pptx
│   └── Sohan Mandal.pdf
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset

`credit_risk_dataset.csv` — 32,581 rows × 12 columns.

| Column | Description |
|---|---|
| `person_age` | Applicant age |
| `person_income` | Annual income |
| `person_home_ownership` | RENT / OWN / MORTGAGE / OTHER |
| `person_emp_length` | Employment length (years) |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Lender-assigned grade (A–G) |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate |
| `loan_percent_income` | Loan amount as % of income |
| `cb_person_default_on_file` | Prior default on record (Y/N) |
| `cb_person_cred_hist_length` | Credit history length |
| `loan_status` | **Target** — 1 = default, 0 = no default |

## Methodology

**Module 1 — Data Cleaning**
Missing `person_emp_length` and `loan_int_rate` filled with median; categorical nulls filled with mode. Outliers clipped: age to 18–100, income/loan amount/loan-to-income ratio to the 99th percentile.

**Module 2 — Feature Engineering**
`cb_person_default_on_file` binary-encoded, `loan_grade` ordinal-encoded (A–G → 1–7), `person_home_ownership` and `loan_intent` one-hot encoded. Numeric features standardized with `StandardScaler`. 80/20 stratified train-test split.

**Module 3 — Model Training**
- Logistic Regression (`max_iter=1000`)
- Random Forest (`n_estimators=200`)

**Module 4 — Model Evaluation**
Accuracy, ROC-AUC, confusion matrix, classification report, and ROC curve comparison between the two models.

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 85.7% | 86.6% |
| **Random Forest** | **93.5%** | **93.4%** |

Random Forest outperforms Logistic Regression on both metrics. The logistic regression coefficients show `person_home_ownership_OWN`, `loan_percent_income`, and `loan_intent_VENTURE` as the strongest signals for default risk.

## Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter

## Getting Started

```bash
git clone <your-repo-url>
cd "Predictive Analysis Using Machine Learning"
pip install -r requirements.txt
jupyter notebook "Code/Predictive Analysis Using Machine Learning.ipynb"
```

## Author

**Sohan Mandal**
