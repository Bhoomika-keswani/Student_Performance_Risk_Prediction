# Student Academic Performance and Risk Prediction

## Project Overview
A machine learning project that predicts student academic performance, identifies failure risk, and provides academic improvement recommendations.

## Group Members
- Ukasha Ahmed
- Bhoomika Keswani

## Objectives
- Predict student Pass/Fail outcomes.
- Identify students at academic risk.
- Perform statistical analysis and EDA.
- Provide data-driven academic recommendations.

## Dataset
- Source: UCI Machine Learning Repository
- Dataset: Student Performance (student-por.csv)
- Total records: 649
- Original columns: 33
- Selected features: 8
- Target: Pass (1) or Fail (0)

## Project Workflow
Data Understanding → Data Cleaning → Statistical Analysis → EDA → Preprocessing → Model Training → Evaluation → Prediction → Risk Analysis → Decision Making

## Machine Learning Models
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Support Vector Machine
- Dummy Classifier (Baseline)

## Model Performance

Best Model: Random Forest (200 trees)

| Metric | Result |
|---|---:|
| CV Accuracy | 90.94% |
| CV Failure F1 | 76.24% |
| Test Accuracy | 87.69% |
| Test Failure Precision | 56.25% |
| Test Failure Recall | 90.00% |
| Test Failure F1 | 69.23% |
| ROC-AUC | 0.9441 |

## Risk Classification

| Estimated Failure Score | Risk Level |
|---|---|
| Below 30% | Low Risk |
| 30% to below 60% | Medium Risk |
| 60% and above | High Risk |

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Joblib
- Streamlit

## Installation

```bash
pip install -r requirements.txt
```

## Run Application

```bash
python -m streamlit run app.py
```

## Confusion Matrix

![Confusion Matrix](graphs/19_confusion_matrix.png)

## Feature Importance

![Feature Importance](graphs/23_feature_importance.png)

## Limitations
The dataset represents two Portuguese schools. Risk thresholds are manually defined, and model scores are not guaranteed outcomes. The system is intended for academic decision support.

## Dataset Attribution
Cortez, P. (2008). Student Performance [Dataset].
UCI Machine Learning Repository.

https://doi.org/10.24432/C5TG7T

Dataset license: CC BY 4.0
https://creativecommons.org/licenses/by/4.0/

The cleaned dataset is derived from the original dataset through data validation and CSV formatting.

## Conclusion
The project combines machine learning, statistical analysis, academic risk assessment, and decision support to help identify students who may benefit from additional academic assistance.
