
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "cleaned_data.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
GRAPH_DIR = BASE_DIR / "graphs"

RANDOM_STATE = 42

# ==========================================
# 2. FEATURE SELECTION
# ==========================================

NUMERICAL_FEATURES = [
    "G1",
    "G2",
    "studytime",
    "failures",
    "traveltime"
]

CATEGORICAL_FEATURES = [
    "schoolsup",
    "famsup",
    "higher"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ==========================================
# 3. LOAD DATA AND CREATE TARGET
# ==========================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    # Target must not contain missing grades
    df = df.dropna(subset=["G3"]).copy()

    # Pass = 1, Fail = 0
    df["result"] = (df["G3"] >= 10).astype(int)

    X = df[FEATURES].copy()
    y = df["result"].copy()

    return X, y


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

def get_train_test_data():

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# ==========================================
# 5. PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor():

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            NUMERICAL_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    return preprocessor


# ==========================================
# 6. PREPROCESSING SUMMARY
# ==========================================

if __name__ == "__main__":

    X, y = load_data()

    print("===== DATA PREPROCESSING =====")

    print("\nTotal Samples:", len(X))
    print("Selected Features:", FEATURES)
    print("Total Features:", X.shape[1])

    print("\n===== TARGET DISTRIBUTION =====")
    print(y.value_counts().rename({
        0: "Fail",
        1: "Pass"
    }))

    X_train, X_test, y_train, y_test = (
        get_train_test_data()
    )

    print("\n===== TRAIN TEST SPLIT =====")

    print("Training Features:", X_train.shape)
    print("Testing Features:", X_test.shape)

    print("\nTraining Target Distribution:")
    print(y_train.value_counts())

    print("\nTesting Target Distribution:")
    print(y_test.value_counts())

    preprocessor = create_preprocessor()

    # Demonstration of preprocessing
    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print("\n===== TRANSFORMED DATA =====")

    print(
        "Processed Training Shape:",
        X_train_processed.shape
    )

    print(
        "Processed Testing Shape:",
        X_test_processed.shape
    )

    print("\nTransformed Feature Names:")

    print(
        preprocessor.get_feature_names_out()
    )

    print("\nFirst 5 Processed Records:")

    print(X_train_processed[:5].round(3))

    print("\n===== PREPROCESSING COMPLETED =====")
