
from prediction import (
    predict_student,
    get_student_input
)

# ==========================================
# 1. CLASSIFY ACADEMIC RISK
# ==========================================

def classify_risk(failure_probability):

    if not 0 <= failure_probability <= 1:
        raise ValueError("Invalid failure score")

    if failure_probability < 0.30:

        return "Low Risk"

    elif failure_probability < 0.60:

        return "Medium Risk"

    else:

        return "High Risk"


# ==========================================
# 2. GENERATE RECOMMENDATIONS
# ==========================================

def generate_recommendations(student, risk_level):

    recommendations = []

    # Risk-based recommendations

    if risk_level == "Low Risk":

        recommendations.append(
            "Continue routine academic monitoring."
        )

        recommendations.append(
            "Maintain consistent study habits."
        )

    elif risk_level == "Medium Risk":

        recommendations.append(
            "Arrange additional academic support."
        )

        recommendations.append(
            "Review academic progress weekly."
        )

    else:

        recommendations.append(
            "Arrange a prompt teacher review."
        )

        recommendations.append(
            "Create an individualized improvement plan."
        )

        recommendations.append(
            "Schedule regular academic follow-ups."
        )

    # Feature-based recommendations

    if student["G1"] < 10:

        recommendations.append(
            "Review weak topics from the first period."
        )

    if student["G2"] < 10:

        recommendations.append(
            "Provide support for second-period topics."
        )

    if student["G2"] < student["G1"]:

        recommendations.append(
            "Investigate the decline in academic marks."
        )

    if student["studytime"] == 1:

        recommendations.append(
            "Discuss a manageable weekly study schedule."
        )

    if student["failures"] > 0:

        recommendations.append(
            "Review previous academic difficulties."
        )

    if student["schoolsup"] == "no":

        recommendations.append(
            "Discuss access to school tutoring."
        )

    if student["famsup"] == "no":

        recommendations.append(
            "Explore available learning support."
        )

    if student["traveltime"] >= 3:

        recommendations.append(
            "Consider flexible study arrangements."
        )

    return recommendations


# ==========================================
# 3. COMPLETE DECISION SUPPORT FUNCTION
# ==========================================

def analyze_student(student):

    result = predict_student(student)

    risk_level = classify_risk(
        result["fail_probability"]
    )

    recommendations = generate_recommendations(
        student,
        risk_level
    )

    result["risk_level"] = risk_level

    result["recommendations"] = recommendations

    return result


# ==========================================
# 4. RUN DECISION SUPPORT SYSTEM
# ==========================================

if __name__ == "__main__":

    try:

        student = get_student_input()

        result = analyze_student(student)

        print("\n===== ACADEMIC RISK REPORT =====")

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
            "Academic Risk:",
            result["risk_level"]
        )

        print("\n===== RECOMMENDED ACTIONS =====")

        for i, recommendation in enumerate(
            result["recommendations"],
            start=1
        ):

            print(f"{i}. {recommendation}")

        print(
            "\nFinal decisions require teacher review."
        )

    except ValueError as error:

        print("Invalid Input:", error)
