# Employee Attrition Prediction System

A machine learning pipeline that analyzes employee data and predicts whether an
employee is likely to **stay** or **leave** an organization. Built end-to-end
in Python — from data cleaning through model deployment — using a synthetic
1,500-record HR dataset with realistic, correlated attrition patterns.

## Overview

Employee turnover is costly and often preventable. This project builds a
classification system that flags at-risk employees based on measurable
factors like overtime, job satisfaction, tenure, income, and workload — so
HR teams can act before someone leaves rather than after.

## Features

- **Data cleaning** — duplicate removal, missing-value imputation, outlier
  detection (IQR method)
- **Exploratory data analysis** — attrition rate by department, overtime,
  satisfaction, and tenure; correlation analysis across all numeric features
- **Visualization** — attrition distribution, department breakdown, age/income
  distributions, and a full correlation heatmap (Matplotlib + Seaborn)
- **Model training** — Logistic Regression, Decision Tree, and Random Forest
  classifiers, each evaluated on accuracy, precision, recall, F1-score, and
  ROC-AUC, with class-weight balancing to handle the minority "Leave" class
- **Model comparison & selection** — automatic best-model selection based on
  F1-score, with the winning model, scaler, and encoders persisted via Joblib
- **Prediction system** — a callable function that takes an employee profile
  and returns a Stay/Leave prediction with probability

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `Scikit-learn` · `Joblib`

## Project Structure

```
├── employee_attrition_system.ipynb   # Full pipeline, executed end-to-end
├── cleaned_employee_data.csv         # Cleaned dataset
├── employee_analysis.csv             # Key EDA metrics summary
├── employee_attrition_model.pkl      # Best trained model (+ scaler/encoders)
└── charts/                           # Saved visualizations
```

## Results

| Model               | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | 0.77     | 0.42      | 0.73   | 0.54     |
| Decision Tree        | —        | —         | —      | —        |
| Random Forest        | —        | —         | —      | —        |

*(Full comparison table generated in the notebook — Logistic Regression was
selected as the best-performing model by F1-score.)*

## Usage

```python
predict_attrition(
    age=29, department="Sales", job_role="Sales Executive", monthly_income=4200,
    years_at_company=2, job_satisfaction=1, overtime="Yes", num_projects=6,
    avg_monthly_hours=230, performance_rating=3
)
# → 🔴 Employee May Leave | Probability of leaving: 68.4%
```

## Getting Started

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
jupyter notebook employee_attrition_system.ipynb
```

## Notes

The dataset is synthetically generated with realistic, weighted relationships
between features and attrition (overtime, low satisfaction, no recent
promotion, and long commutes all increase leave probability) rather than
random labels, so the models have genuine signal to learn from. Swap in a
real HR export by matching the column schema in the notebook.

## License

MIT
