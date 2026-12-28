
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "cleaned_data.csv"

df = pd.read_csv(DATA_PATH)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)

print("===== STATISTICAL ANALYSIS =====")
print("Dataset Shape:", df.shape)

# ==========================================
# 2. DESCRIPTIVE STATISTICS
# ==========================================

print("\n===== DESCRIPTIVE STATISTICS =====")

numerical_cols = df.select_dtypes(
    include="number"
).columns

summary = pd.DataFrame({
    "Mean": df[numerical_cols].mean(),
    "Median": df[numerical_cols].median(),
    "Mode": df[numerical_cols].mode().iloc[0],
    "Variance": df[numerical_cols].var(),
    "Std": df[numerical_cols].std(),
    "Minimum": df[numerical_cols].min(),
    "Maximum": df[numerical_cols].max(),
    "Range": (
        df[numerical_cols].max()
        - df[numerical_cols].min()
    ),
    "Skewness": df[numerical_cols].skew(),
    "Kurtosis": df[numerical_cols].kurt()
})

print(summary.round(3))

# ==========================================
# 3. QUARTILES AND IQR
# ==========================================

print("\n===== QUARTILES AND IQR =====")

selected_cols = ["age", "absences", "G1", "G2", "G3"]

quartiles = pd.DataFrame({
    "Q1": df[selected_cols].quantile(0.25),
    "Q2": df[selected_cols].quantile(0.50),
    "Q3": df[selected_cols].quantile(0.75)
})

quartiles["IQR"] = quartiles["Q3"] - quartiles["Q1"]

print(quartiles)

# ==========================================
# 4. CATEGORICAL STATISTICS
# ==========================================

print("\n===== CATEGORICAL STATISTICS =====")

categorical_cols = df.select_dtypes(
    exclude="number"
).columns

for col in categorical_cols:
    print(f"\nColumn: {col}")
    print(df[col].value_counts())

# ==========================================
# 5. CREATE PASS/FAIL TARGET
# ==========================================

print("\n===== PASS / FAIL ANALYSIS =====")

df["result"] = np.where(df["G3"] >= 10, 1, 0)

df["result_label"] = df["result"].map({
    1: "Pass",
    0: "Fail"
})

print(df["result_label"].value_counts())

total_students = len(df)
passed_students = (df["result"] == 1).sum()
failed_students = (df["result"] == 0).sum()

pass_rate = passed_students / total_students * 100
fail_rate = failed_students / total_students * 100

print("Total Students:", total_students)
print("Passed Students:", passed_students)
print("Failed Students:", failed_students)

print(f"Pass Rate: {pass_rate:.2f}%")
print(f"Fail Rate: {fail_rate:.2f}%")

# ==========================================
# 6. PROBABILITY ANALYSIS
# ==========================================

print("\n===== EMPIRICAL PROBABILITY =====")

print(f"P(Pass): {passed_students / total_students:.4f}")
print(f"P(Fail): {failed_students / total_students:.4f}")

# Conditional probability of failure
# among students with previous failures

previous_failures = df[df["failures"] > 0]

if len(previous_failures) > 0:

    conditional_probability = (
        previous_failures["result"] == 0
    ).mean()

    print(
        "P(Fail | Previous Failures):",
        round(conditional_probability, 4)
    )

# ==========================================
# 7. CORRELATION ANALYSIS
# ==========================================

print("\n===== CORRELATION WITH FINAL MARKS =====")

correlation = df[numerical_cols].corr()

target_correlation = correlation["G3"].sort_values(
    ascending=False
)

print(target_correlation.round(4))

# Spearman correlation for ordinal study time

rho, p_value = stats.spearmanr(
    df["studytime"],
    df["G3"]
)

print("\nStudy Time vs Final Marks")
print(f"Spearman Correlation: {rho:.4f}")
print(f"P-value: {p_value:.6g}")

# ==========================================
# 8. GROUP-BASED PERFORMANCE ANALYSIS
# ==========================================

print("\n===== PERFORMANCE BY STUDY TIME =====")

study_analysis = df.groupby("studytime").agg(
    Total_Students=("G3", "count"),
    Average_Marks=("G3", "mean"),
    Pass_Rate=("result", "mean")
)

study_analysis["Pass_Rate"] *= 100

print(study_analysis.round(2))

print("\n===== PERFORMANCE BY PREVIOUS FAILURES =====")

failure_analysis = df.groupby("failures").agg(
    Total_Students=("G3", "count"),
    Average_Marks=("G3", "mean"),
    Pass_Rate=("result", "mean")
)

failure_analysis["Pass_Rate"] *= 100

print(failure_analysis.round(2))

print("\n===== PASS VS FAIL STUDENTS =====")

group_comparison = df.groupby("result_label")[
    ["G1", "G2", "studytime", "absences", "failures"]
].mean()

print(group_comparison.round(2))

# ==========================================
# 9. INFERENTIAL STATISTICS
# ==========================================

alpha = 0.05

def hypothesis_decision(p_value):
    if p_value < alpha:
        print("Decision: Reject Null Hypothesis (H0)")
        print("Result: Statistically Significant")
    else:
        print("Decision: Fail to Reject H0")
        print("Result: Not Statistically Significant")

# Test 1: Welch Independent T-Test

print("\n===== WELCH T-TEST =====")
print("Previous Failures vs Final Marks")

no_failures = df[df["failures"] == 0]["G3"]
has_failures = df[df["failures"] > 0]["G3"]

t_stat, p_value = stats.ttest_ind(
    no_failures,
    has_failures,
    equal_var=False
)

print(f"Mean without failures: {no_failures.mean():.2f}")
print(f"Mean with failures: {has_failures.mean():.2f}")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.6g}")

hypothesis_decision(p_value)

# Test 2: One-Way ANOVA

print("\n===== ONE-WAY ANOVA =====")
print("Study Time vs Final Marks")

study_groups = [
    group["G3"].values
    for _, group in df.groupby("studytime")
]

f_stat, p_value = stats.f_oneway(*study_groups)

print(f"F-statistic: {f_stat:.4f}")
print(f"P-value: {p_value:.6g}")

hypothesis_decision(p_value)

# Test 3: Chi-Square Test

print("\n===== CHI-SQUARE TEST =====")
print("Previous Failures vs Pass/Fail Result")

contingency_table = pd.crosstab(
    df["failures"] > 0,
    df["result_label"]
)

print(contingency_table)

chi2, p_value, dof, expected = stats.chi2_contingency(
    contingency_table
)

print(f"Chi-Square Statistic: {chi2:.4f}")
print(f"Degrees of Freedom: {dof}")
print(f"P-value: {p_value:.6g}")
print("Minimum Expected Count:", expected.min())

hypothesis_decision(p_value)

# ==========================================
# 10. CONFIDENCE INTERVAL
# ==========================================

print("\n===== 95% CONFIDENCE INTERVAL =====")

mean_marks = df["G3"].mean()
standard_error = stats.sem(df["G3"])

lower, upper = stats.t.interval(
    confidence=0.95,
    df=len(df) - 1,
    loc=mean_marks,
    scale=standard_error
)

print(f"Mean Final Marks: {mean_marks:.4f}")
print(f"Lower Limit: {lower:.4f}")
print(f"Upper Limit: {upper:.4f}")

# ==========================================
# 11. SAVE STATISTICAL REPORTS
# ==========================================

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

summary.to_csv(
    REPORT_DIR / "descriptive_statistics.csv"
)

correlation.to_csv(
    REPORT_DIR / "correlation_matrix.csv"
)

study_analysis.to_csv(
    REPORT_DIR / "studytime_analysis.csv"
)

failure_analysis.to_csv(
    REPORT_DIR / "failure_analysis.csv"
)

group_comparison.to_csv(
    REPORT_DIR / "pass_fail_comparison.csv"
)

print("\n===== ANALYSIS COMPLETED =====")
print("Statistical reports saved successfully!")
print("Reports Location:", REPORT_DIR)
