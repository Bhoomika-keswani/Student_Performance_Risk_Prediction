import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "student-por.csv"
OUTPUT_PATH = BASE_DIR / "dataset" / "cleaned_data.csv"

df = pd.read_csv(DATA_PATH, sep=";")

original_shape = df.shape

print("===== ORIGINAL DATASET =====")
print("Original Shape:", original_shape)

print("\n===== COLUMN NAME CLEANING =====")

df.columns = df.columns.str.strip()

print(df.columns.tolist())

print("\n===== CATEGORICAL DATA CLEANING =====")

categorical_cols = df.select_dtypes(
    exclude="number"
).columns.tolist()

for col in categorical_cols:
    df[col] = df[col].str.strip()

print("Extra spaces removed from categorical columns.")

print("\n===== MISSING VALUES =====")

df.replace(
    ["", "?", "NA", "N/A", "null", "None"],
    np.nan,
    inplace=True
)

print(df.isnull().sum())

total_missing = df.isnull().sum().sum()

print("Total Missing Values:", total_missing)

print("\n===== DUPLICATE RECORDS =====")

duplicates = df.duplicated().sum()

print("Duplicates Before Cleaning:", duplicates)

df = df.drop_duplicates().reset_index(drop=True)

print("Duplicates After Cleaning:", df.duplicated().sum())


print("\n===== DATA TYPE VALIDATION =====")

numerical_cols = [
    "age", "Medu", "Fedu", "traveltime",
    "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc",
    "health", "absences", "G1", "G2", "G3"
]

for col in numerical_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print(df.dtypes)


print("\n===== NUMERICAL RANGE VALIDATION =====")

valid_ranges = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20)
}

total_invalid = 0

for col, (minimum, maximum) in valid_ranges.items():

    invalid_mask = (
        (df[col] < minimum) |
        (df[col] > maximum) |
        (df[col] % 1 != 0)
    ) & df[col].notna()

    count = invalid_mask.sum()
    total_invalid += count

    print(f"{col}: {count} invalid values")

    df.loc[invalid_mask, col] = np.nan

invalid_absences = (
    (df["absences"] < 0) |
    (df["absences"] % 1 != 0)
) & df["absences"].notna()

total_invalid += invalid_absences.sum()

print("Invalid absences:", invalid_absences.sum())

df.loc[invalid_absences, "absences"] = np.nan

print("Total Invalid Numerical Values:", total_invalid)

print("\n===== CATEGORICAL VALIDATION =====")

valid_categories = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services",
             "at_home", "other"],
    "Fjob": ["teacher", "health", "services",
             "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"]
}

yes_no_columns = [
    "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher",
    "internet", "romantic"
]

for col in yes_no_columns:
    valid_categories[col] = ["yes", "no"]

for col, allowed_values in valid_categories.items():

    invalid_mask = (
        ~df[col].isin(allowed_values)
        & df[col].notna()
    )

    print(f"{col}: {invalid_mask.sum()} invalid values")

    df.loc[invalid_mask, col] = np.nan


    print("\n===== OUTLIER DETECTION (IQR) =====")

outlier_columns = [
    "age", "absences", "G1", "G2", "G3"
]

for col in outlier_columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    print(f"\nColumn: {col}")
    print(f"Q1: {Q1}")
    print(f"Q3: {Q3}")
    print(f"IQR: {IQR}")
    print(f"Lower Bound: {lower_bound}")
    print(f"Upper Bound: {upper_bound}")
    print(f"Total Outliers: {len(outliers)}")

print("\nValid outliers retained for risk analysis.")

print("\n===== FINAL DATA VALIDATION =====")

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

print("\n===== CLEANING SUMMARY =====")

print("Original Shape:", original_shape)
print("Cleaned Shape:", df.shape)
print("Rows Removed:", original_shape[0] - df.shape[0])

df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("File Location:", OUTPUT_PATH)