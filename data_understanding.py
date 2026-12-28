
import pandas as pd
from pathlib import Path

# Dataset path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "student-por.csv"

# Load dataset
df = pd.read_csv(DATA_PATH, sep=";")

# Display first 5 rows
print("\n===== FIRST 5 ROWS =====")
print(df.head())

# Display last 5 rows
print("\n===== LAST 5 ROWS =====")
print(df.tail())

# Dataset dimensions
print("\n===== DATASET SHAPE =====")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# Column names
print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

# Dataset information
print("\n===== DATASET INFORMATION =====")
df.info()

# Data types
print("\n===== DATA TYPES =====")
print(df.dtypes)

# Numerical columns
numerical_cols = df.select_dtypes(
    include="number"
).columns.tolist()

print("\n===== NUMERICAL COLUMNS =====")
print(numerical_cols)
print("Total:", len(numerical_cols))

# Categorical columns
categorical_cols = df.select_dtypes(
    exclude="number"
).columns.tolist()

print("\n===== CATEGORICAL COLUMNS =====")
print(categorical_cols)
print("Total:", len(categorical_cols))

# Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())
print("Total Missing:", df.isnull().sum().sum())

# Duplicate records
print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

# Unique values
print("\n===== UNIQUE VALUES =====")
print(df.nunique())

# Statistical overview
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe().T)
