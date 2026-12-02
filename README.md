# Employee Attrition Risk Prediction (Random Forest vs. Logistic Regression)

A binary classification pipeline for predicting employee attrition risk from historical HR workforce metrics, benchmarking  a Random Forest Classifier a against Logistic Regression on the IBM HR Analytics Employee Attrition & Performance dataset.

## Project Overview & Goal

Unexpected employee turnover disrupts continuity, erodes institutional knowledge, and increases recruitment costs. This project builds a reproducible machine learning pipeline that produces both a binary attrition prediction (`Yes`/`No`) and a calibrated risk probability score (`0.0` to `1.0`) for each employee record while ranking the top features driving attrition risk.

### Key Specifications

* **Dataset:** IBM HR Analytics Employee Attrition & Performance (`resources/WA_Fn-UseC_-HR-Employee-Attrition.csv` )
* **Target Variable:** `Attrition` (`Yes` / `No`, imbalanced at roughly 16% `Yes`)
* **Models:** Random Forest Classifier (primary) benchmarked against Logistic Regression (baseline)
* **Imbalance & Overfitting Controls:** Stratified train/test split, class weighting (`balanced`), constrained tree depth (`max_depth`) and minimum leaf samples (`min_samples_leaf`), cross-validation, and deterministic random seed (`random_state=42`)
* **Outputs & Metrics:** Confusion matrix, Accuracy, Precision, Recall, F1-Score, ROC-AUC, top attrition drivers, and per-employee risk scores
* **Data Privacy:** Uses only public, anonymized benchmark HR data—no PII or proprietary organizational data

## System Requirements

### Hardware Requirements

* **Processor:** Multi-core CPU (Intel Core i5/i7 or equivalent)
* **Memory:** 16 GB RAM recommended
* **Storage:** 256 GB+ SSD with at least a few hundred megabytes free for dataset, environment, and outputs
* **GPU:** Not required for tabular Random Forest / Logistic Regression modeling on this dataset

### Software & Platform Requirements

* **Operating Systems:** Windows 11 (64-bit) or macOS (local development environment)
* **Editor / IDE:** Visual Studio Code (VS Code) with the Python / Jupyter extensions (or Jupyter Notebook)
* **Runtime & Libraries:** Python 3.11+ (with `numpy`, `pandas`, and `scikit-learn`; optional `imbalanced-learn`, `matplotlib`, and `seaborn` for extended EDA/visualization)

## Repository Structure

```text

├── README.md
├── attrition_pipeline.py
├── resources/
   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
```
