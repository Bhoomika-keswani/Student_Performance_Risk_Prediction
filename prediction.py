
import pandas as pd
import joblib

from functools import lru_cache
from preprocessing import MODEL_DIR, FEATURES

# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_model():

    return joblib.load(
        MODEL_DIR / "best_model.pkl"
    )


# ==========================================
# 2. VALIDATE STUDENT INFORMATION
# ==========================================

def validate_student(student):

    valid_ranges = {
        "G1": (0, 20),
        "G2": (0, 20),
        "studytime": (1, 4),
        "failures": (0, 3),
        "traveltime": (1, 4)
    }

    for feature in FEATURES:

        if feature not in student:
            raise ValueError(
                f"Missing feature: {feature}"
            )

    for feature, (minimum, maximum) in valid_ranges.items():

        value = student[feature]

        if not isinstance(value, (int, float)):
            raise ValueError(
                f"{feature} must be numerical"
            )

        if not minimum <= value <= maximum:
            raise ValueError(
                f"{feature} must be between "
                f"{minimum} and {maximum}"
            )

        if value % 1 != 0:
            raise ValueError(
                f"{feature} must be a whole number"
            )

    for feature in ["schoolsup", "famsup", "higher"]:

        if student[feature] not in ["yes", "no"]:

            raise ValueError(
                f"{feature} must be yes or no"
            )


# ==========================================
# 3. PREDICTION FUNCTION
# ==========================================

def predict_student(student):

    validate_student(student)

    model = load_model()

    student_df = pd.DataFrame(
        [student],
        columns=FEATURES
    )

    prediction = model.predict(student_df)[0]

    probabilities = model.predict_proba(
        student_df
    )[0]

    probability_map = dict(
        zip(model.classes_, probabilities)
    )

    pass_probability = float(
        probability_map[1]
    )

    fail_probability = float(
        probability_map[0]
    )

    return {
        "prediction": (
            "Pass" if prediction == 1 else "Fail"
        ),

        "pass_probability": pass_probability,

        "fail_probability": fail_probability
    }


# ==========================================
# 4. TAKE USER INPUT
# ==========================================

def get_student_input():

    print("\n===== ENTER STUDENT INFORMATION =====")

    student = {}

    student["G1"] = int(
        input("First Period Marks (0-20): ")
    )

    student["G2"] = int(
        input("Second Period Marks (0-20): ")
    )

    print("\nStudy Time Categories:")
    print("1 = Less than 2 hours")
    print("2 = 2 to 5 hours")
    print("3 = 5 to 10 hours")
    print("4 = More than 10 hours")

    student["studytime"] = int(
        input("Study Time (1-4): ")
    )

    student["failures"] = int(
        input("Previous Failures (0-3): ")
    )

    print("\nTravel Time Categories:")
    print("1 = Less than 15 minutes")
    print("2 = 15 to 30 minutes")
    print("3 = 30 to 60 minutes")
    print("4 = More than 60 minutes")

    student["traveltime"] = int(
        input("Travel Time (1-4): ")
    )

    student["schoolsup"] = input(
        "School Support (yes/no): "
    ).strip().lower()

    student["famsup"] = input(
        "Family Support (yes/no): "
    ).strip().lower()

    student["higher"] = input(
        "Higher Education Intention (yes/no): "
    ).strip().lower()

    return student


# ==========================================
# 5. RUN PREDICTION
# ==========================================

if __name__ == "__main__":

    try:

        student = get_student_input()

        result = predict_student(student)

        print("\n===== STUDENT PREDICTION =====")

        print(
            "Predicted Result:",
            result["prediction"]
        )

        print(
            f"Estimated Pass Score: "
            f"{result['pass_probability'] * 100:.2f}%"
        )

        print(
            f"Estimated Failure Score: "
            f"{result['fail_probability'] * 100:.2f}%"
        )

        print(
            "\nNote: Model estimates are not "
            "guaranteed outcomes."
        )

    except ValueError as error:

        print("Invalid Input:", error)
