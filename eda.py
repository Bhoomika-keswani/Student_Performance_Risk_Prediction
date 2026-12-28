
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. LOAD DATASET AND SETUP
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "cleaned_data.csv"

GRAPH_DIR = BASE_DIR / "graphs"
GRAPH_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

df["result"] = np.where(df["G3"] >= 10, 1, 0)

df["result_label"] = df["result"].map({
    1: "Pass",
    0: "Fail"
})

print("===== EXPLORATORY DATA ANALYSIS =====")
print("Dataset Shape:", df.shape)


# Function to save graphs
def save_graph(filename):
    plt.tight_layout()
    plt.savefig(
        GRAPH_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Graph saved: {filename}")


# ==========================================
# 2. PASS / FAIL DISTRIBUTION
# ==========================================

plt.figure(figsize=(7, 5))

ax = sns.countplot(
    data=df,
    x="result_label",
    hue="result_label",
    order=["Pass", "Fail"],
    palette={"Pass": "green", "Fail": "red"},
    legend=False
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Student Pass and Fail Distribution")
plt.xlabel("Final Result")
plt.ylabel("Number of Students")

save_graph("01_pass_fail_distribution.png")


# ==========================================
# 3. PASS / FAIL PERCENTAGE
# ==========================================

result_counts = df["result_label"].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    result_counts.values,
    labels=result_counts.index,
    autopct="%1.1f%%",
    colors=[
        "green" if label == "Pass" else "red"
        for label in result_counts.index
    ],
    startangle=90,
    explode=[0.03] * len(result_counts)
)

plt.title("Student Result Percentage")

save_graph("02_result_percentage.png")


# ==========================================
# 4. FINAL MARKS DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="G3",
    discrete=True,
    kde=True,
    color="steelblue"
)

plt.axvline(
    10,
    color="red",
    linestyle="--",
    label="Passing Marks"
)

plt.axvline(
    df["G3"].mean(),
    color="green",
    linestyle="--",
    label="Mean Marks"
)

plt.title("Final Marks Distribution")
plt.xlabel("Final Marks (G3)")
plt.ylabel("Frequency")
plt.legend()

save_graph("03_final_marks_distribution.png")


# ==========================================
# 5. ACADEMIC PERFORMANCE ACROSS PERIODS
# ==========================================

grade_data = df[["G1", "G2", "G3"]].melt(
    var_name="Academic Period",
    value_name="Marks"
)

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=grade_data,
    x="Academic Period",
    y="Marks",
    hue="Academic Period",
    palette="Set2",
    legend=False
)

plt.title("Academic Performance Across Periods")
plt.ylabel("Marks out of 20")

save_graph("04_academic_performance.png")


# ==========================================
# 6. STUDY TIME VS FINAL MARKS
# ==========================================

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="studytime",
    y="G3",
    hue="studytime",
    palette="Blues",
    legend=False
)

plt.title("Study Time vs Final Marks")
plt.xlabel("Weekly Study Time")
plt.ylabel("Final Marks")

plt.xticks(
    [0, 1, 2, 3],
    ["<2 Hours", "2-5 Hours",
     "5-10 Hours", ">10 Hours"]
)

save_graph("05_studytime_vs_marks.png")


# ==========================================
# 7. ABSENCES VS FINAL MARKS
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="absences",
    y="G3",
    hue="result_label",
    palette={"Pass": "green", "Fail": "red"},
    alpha=0.65
)

plt.axhline(
    10,
    color="black",
    linestyle="--"
)

plt.title("Absences vs Final Marks")
plt.xlabel("Number of Absences")
plt.ylabel("Final Marks")

save_graph("06_absences_vs_marks.png")


# ==========================================
# 8. PREVIOUS FAILURES VS FAILURE RATE
# ==========================================

failure_rate = (
    df.groupby("failures")["result"]
    .apply(lambda x: (x == 0).mean() * 100)
    .reset_index(name="Failure Rate")
)

plt.figure(figsize=(9, 6))

ax = sns.barplot(
    data=failure_rate,
    x="failures",
    y="Failure Rate",
    color="indianred"
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%")

plt.title("Previous Failures vs Current Failure Rate")
plt.xlabel("Number of Previous Failures")
plt.ylabel("Failure Rate (%)")
plt.ylim(0, 110)

save_graph("07_previous_failures_risk.png")


# ==========================================
# 9. STUDY TIME VS PASS RATE
# ==========================================

study_rate = (
    df.groupby("studytime")["result"]
    .mean()
    .mul(100)
    .reset_index(name="Pass Rate")
)

plt.figure(figsize=(9, 6))

ax = sns.barplot(
    data=study_rate,
    x="studytime",
    y="Pass Rate",
    color="seagreen"
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%")

plt.title("Study Time vs Pass Rate")
plt.xlabel("Study Time Category")
plt.ylabel("Pass Rate (%)")
plt.ylim(0, 110)

save_graph("08_studytime_pass_rate.png")


# ==========================================
# 10. CORRELATION HEATMAP
# ==========================================

numerical_data = df.select_dtypes(
    include="number"
).drop(columns=["result"])

correlation = numerical_data.corr()

plt.figure(figsize=(15, 11))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title("Numerical Feature Correlation Heatmap")

save_graph("09_correlation_heatmap.png")


# ==========================================
# 11. CORRELATION WITH FINAL MARKS
# ==========================================

target_corr = (
    correlation["G3"]
    .drop("G3")
    .sort_values()
)

plt.figure(figsize=(10, 8))

colors = [
    "green" if value >= 0 else "red"
    for value in target_corr
]

plt.barh(
    target_corr.index,
    target_corr.values,
    color=colors
)

plt.axvline(0, color="black")
plt.title("Feature Correlation with Final Marks")
plt.xlabel("Pearson Correlation Coefficient")

save_graph("10_target_correlation.png")


# ==========================================
# 12. G1 AND G2 VS FINAL MARKS
# ==========================================

for col in ["G1", "G2"]:

    plt.figure(figsize=(9, 6))

    sns.regplot(
        data=df,
        x=col,
        y="G3",
        scatter_kws={"alpha": 0.4},
        line_kws={"color": "red"}
    )

    plt.title(f"{col} Marks vs Final Marks")
    plt.xlabel(f"{col} Marks")
    plt.ylabel("Final Marks (G3)")

    save_graph(f"11_{col}_vs_G3.png")


# ==========================================
# 13. PASS / FAIL FEATURE COMPARISON
# ==========================================

comparison_cols = [
    "G1",
    "G2",
    "studytime",
    "absences",
    "failures"
]

for col in comparison_cols:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="result_label",
        y=col,
        hue="result_label",
        order=["Pass", "Fail"],
        palette={"Pass": "green", "Fail": "red"},
        legend=False
    )

    plt.title(f"{col} Comparison: Pass vs Fail")
    plt.xlabel("Student Result")
    plt.ylabel(col)

    save_graph(f"12_{col}_comparison.png")


# ==========================================
# 14. EXPLORATORY RISK GROUP ANALYSIS
# ==========================================

df["absence_group"] = pd.cut(
    df["absences"],
    bins=[-1, 5, 10, 15, np.inf],
    labels=["0-5", "6-10", "11-15", "16+"]
)

absence_risk = (
    df.groupby("absence_group", observed=True)
    .agg(
        Total_Students=("result", "size"),
        Failure_Rate=("result",
                      lambda x: (x == 0).mean() * 100)
    )
    .reset_index()
)

plt.figure(figsize=(9, 6))

ax = sns.barplot(
    data=absence_risk,
    x="absence_group",
    y="Failure_Rate",
    color="orange"
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%")

plt.title("Failure Rate by Absence Group")
plt.xlabel("Number of Absences")
plt.ylabel("Observed Failure Rate (%)")
plt.ylim(0, 110)

save_graph("13_absence_risk_analysis.png")


# ==========================================
# 15. FINAL EDA SUMMARY
# ==========================================

print("\n===== PASS / FAIL COUNTS =====")
print(df["result_label"].value_counts())

print("\n===== CORRELATION WITH FINAL MARKS =====")
print(target_corr.sort_values(ascending=False))

print("\n===== PREVIOUS FAILURES RISK =====")
print(failure_rate.round(2))

print("\n===== STUDY TIME PASS RATE =====")
print(study_rate.round(2))

print("\n===== ABSENCE RISK ANALYSIS =====")
print(absence_risk.round(2))

print("\n===== EDA COMPLETED SUCCESSFULLY =====")
print("All graphs saved in:", GRAPH_DIR)
