
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss
)

from sklearn.calibration import calibration_curve

from preprocessing import (
    get_train_test_data,
    MODEL_DIR,
    REPORT_DIR,
    GRAPH_DIR
)

# ==========================================
# 1. LOAD MODEL AND TEST DATA
# ==========================================

model = joblib.load(MODEL_DIR / "best_model.pkl")

model_name = (
    MODEL_DIR / "best_model_name.txt"
).read_text(encoding="utf-8").strip()

X_train, X_test, y_train, y_test = (
    get_train_test_data()
)

GRAPH_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("===== MODEL EVALUATION =====")
print("Best Model:", model_name)
print("Testing Samples:", len(X_test))

# ==========================================
# 2. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

fail_index = list(model.classes_).index(0)

failure_probabilities = model.predict_proba(
    X_test
)[:, fail_index]

# Convert failure into positive class
# for risk-related evaluation

y_failure = (y_test == 0).astype(int)

# ==========================================
# 3. EVALUATION METRICS
# ==========================================

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),

    "Balanced Accuracy": balanced_accuracy_score(
        y_test, y_pred
    ),

    "Failure Precision": precision_score(
        y_test, y_pred,
        pos_label=0,
        zero_division=0
    ),

    "Failure Recall": recall_score(
        y_test, y_pred,
        pos_label=0,
        zero_division=0
    ),

    "Failure F1": f1_score(
        y_test, y_pred,
        pos_label=0,
        zero_division=0
    ),

    "ROC AUC": roc_auc_score(
        y_failure,
        failure_probabilities
    ),

    "Average Precision": average_precision_score(
        y_failure,
        failure_probabilities
    ),

    "Brier Score": brier_score_loss(
        y_failure,
        failure_probabilities
    )
}

print("\n===== TEST SET PERFORMANCE =====")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

# ==========================================
# 4. CLASSIFICATION REPORT
# ==========================================

print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Fail", "Pass"],
    zero_division=0
))

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Fail", "Pass"],
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / "classification_report.csv"
)

# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\n===== CONFUSION MATRIX =====")
print(cm)

correct_fail = cm[0, 0]
missed_fail = cm[0, 1]
false_alarm = cm[1, 0]
correct_pass = cm[1, 1]

print("Fail Students Correctly Identified:", correct_fail)
print("Fail Students Missed:", missed_fail)
print("Pass Students Incorrectly Flagged:", false_alarm)
print("Pass Students Correctly Identified:", correct_pass)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.title(f"Confusion Matrix - {model_name}")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "19_confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. ROC CURVE
# ==========================================

fpr, tpr, thresholds = roc_curve(
    y_failure,
    failure_probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {metrics['ROC AUC']:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.title(f"ROC Curve - {model_name}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "20_roc_curve.png",
    dpi=300
)

plt.close()

# ==========================================
# 7. PRECISION RECALL CURVE
# ==========================================

precision, recall, thresholds = (
    precision_recall_curve(
        y_failure,
        failure_probabilities
    )
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"AP = {metrics['Average Precision']:.4f}"
)

plt.axhline(
    y_failure.mean(),
    linestyle="--",
    color="gray",
    label="Baseline Failure Rate"
)

plt.title("Failure Precision-Recall Curve")
plt.xlabel("Failure Recall")
plt.ylabel("Failure Precision")
plt.legend()
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "21_precision_recall_curve.png",
    dpi=300
)

plt.close()

# ==========================================
# 8. MODEL COMPARISON GRAPH
# ==========================================

comparison = pd.read_csv(
    REPORT_DIR / "model_comparison.csv"
)

plot_data = comparison.melt(
    id_vars="Model",
    value_vars=[
        "CV Accuracy",
        "CV Failure Recall",
        "CV Failure F1"
    ],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(13, 7))

sns.barplot(
    data=plot_data,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Machine Learning Model Comparison")
plt.xticks(rotation=25)
plt.ylim(0, 1.05)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "22_model_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessing"]

if hasattr(classifier, "feature_importances_"):

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    })

    importance["Feature"] = (
        importance["Feature"]
        .str.replace("numerical__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    print("\n===== FEATURE IMPORTANCE =====")
    print(importance.to_string(index=False))

    importance.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        color="steelblue"
    )

    plt.title("Random Forest Feature Importance")
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "23_feature_importance.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 10. PROBABILITY CALIBRATION CHECK
# ==========================================

observed_rate, predicted_rate = calibration_curve(
    y_failure,
    failure_probabilities,
    n_bins=5,
    strategy="quantile"
)

plt.figure(figsize=(8, 6))

plt.plot(
    predicted_rate,
    observed_rate,
    marker="o",
    label=model_name
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect Calibration"
)

plt.title("Failure Probability Calibration")
plt.xlabel("Mean Predicted Failure Probability")
plt.ylabel("Observed Failure Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "24_probability_calibration.png",
    dpi=300
)

plt.close()

# ==========================================
# 11. SAVE EVALUATION RESULTS
# ==========================================

metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Score"]
)

metrics_df.to_csv(
    REPORT_DIR / "test_metrics.csv",
    index=False
)

predictions = X_test.copy()

predictions["Actual_Result"] = y_test.map({
    0: "Fail",
    1: "Pass"
})

predictions["Predicted_Result"] = np.where(
    y_pred == 1,
    "Pass",
    "Fail"
)

predictions["Failure_Score_Percent"] = (
    failure_probabilities * 100
).round(2)

predictions["Correct_Prediction"] = (
    y_test.to_numpy() == y_pred
)

predictions.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

print("\n===== MODEL EVALUATION COMPLETED =====")
print("Evaluation reports saved:", REPORT_DIR)
print("Evaluation graphs saved:", GRAPH_DIR)
