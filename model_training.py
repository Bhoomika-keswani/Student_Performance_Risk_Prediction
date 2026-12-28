
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier

from preprocessing import (
    get_train_test_data,
    create_preprocessor,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE
)

# ==========================================
# 1. LOAD TRAINING DATA
# ==========================================

X_train, X_test, y_train, y_test = (
    get_train_test_data()
)

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("===== MACHINE LEARNING MODEL TRAINING =====")

print("Training Samples:", len(X_train))
print("Reserved Testing Samples:", len(X_test))

# ==========================================
# 2. DEFINE MODELS
# ==========================================

models = {

    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=7,
        weights="distance"
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        probability=True,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
}

# ==========================================
# 3. CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Fail = 0 is our priority class

scoring = {

    "accuracy": "accuracy",

    "balanced_accuracy": "balanced_accuracy",

    "failure_precision": make_scorer(
        precision_score,
        pos_label=0,
        zero_division=0
    ),

    "failure_recall": make_scorer(
        recall_score,
        pos_label=0,
        zero_division=0
    ),

    "failure_f1": make_scorer(
        f1_score,
        pos_label=0,
        zero_division=0
    ),

    "roc_auc": "roc_auc"
}

# ==========================================
# 4. TRAIN AND VALIDATE MODELS
# ==========================================

results = []
trained_models = {}

for name, model in models.items():

    print(f"\n===== TRAINING: {name} =====")

    pipeline = Pipeline([
        (
            "preprocessing",
            create_preprocessor()
        ),
        (
            "classifier",
            model
        )
    ])

    # Cross-validation on training data only
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise"
    )

    result = {
        "Model": name,

        "CV Accuracy":
            scores["test_accuracy"].mean(),

        "CV Balanced Accuracy":
            scores["test_balanced_accuracy"].mean(),

        "CV Failure Precision":
            scores["test_failure_precision"].mean(),

        "CV Failure Recall":
            scores["test_failure_recall"].mean(),

        "CV Failure F1":
            scores["test_failure_f1"].mean(),

        "CV Failure F1 Std":
            scores["test_failure_f1"].std(),

        "CV ROC AUC":
            scores["test_roc_auc"].mean()
    }

    results.append(result)

    # Fit complete pipeline on all training data
    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    print(
        f"CV Accuracy: "
        f"{result['CV Accuracy']:.4f}"
    )

    print(
        f"CV Failure Precision: "
        f"{result['CV Failure Precision']:.4f}"
    )

    print(
        f"CV Failure Recall: "
        f"{result['CV Failure Recall']:.4f}"
    )

    print(
        f"CV Failure F1: "
        f"{result['CV Failure F1']:.4f}"
    )

    print(
        f"CV ROC AUC: "
        f"{result['CV ROC AUC']:.4f}"
    )

# ==========================================
# 5. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=[
        "CV Failure F1",
        "CV Failure Recall"
    ],
    ascending=False
).reset_index(drop=True)

print("\n===== MODEL COMPARISON =====")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print(results_df.round(4).to_string(index=False))

# ==========================================
# 6. SELECT BEST MODEL
# ==========================================

eligible_models = results_df[
    results_df["Model"] != "Dummy Classifier"
]

best_model_name = eligible_models.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\n===== BEST MODEL =====")

print("Model Name:", best_model_name)

print(
    "CV Failure F1:",
    round(
        eligible_models.iloc[0]["CV Failure F1"],
        4
    )
)

# ==========================================
# 7. SAVE ALL TRAINED MODELS
# ==========================================

for name, model in trained_models.items():

    filename = (
        name.lower().replace(" ", "_")
        + ".pkl"
    )

    joblib.dump(
        model,
        MODEL_DIR / filename
    )

    print(f"Model saved: {filename}")

# ==========================================
# 8. SAVE BEST MODEL
# ==========================================

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

with open(
    MODEL_DIR / "best_model_name.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(best_model_name)

# ==========================================
# 9. SAVE MODEL COMPARISON REPORT
# ==========================================

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\n===== MODEL TRAINING COMPLETED =====")

print("Best Model:", best_model_name)

print(
    "Best Model Location:",
    MODEL_DIR / "best_model.pkl"
)

print(
    "Comparison Report:",
    REPORT_DIR / "model_comparison.csv"
)

print(
    "Test data reserved for final evaluation."
)
