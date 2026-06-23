"""
01_eda.py
Step 2 of the ML lifecycle: Obtain and understand the data.

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
From the project root folder:
    python notebooks/01_eda.py

This script assumes the standard project folder layout:

    diabetes_project/
    +-- data/
    +-- figures/
    +-- outputs/
    +-- notebooks/        <- this file lives here
    +-- models/
    +-- report/

It locates the project root automatically (one level up from this file),
so you do NOT need to edit any paths by hand, as long as you keep the
folder structure intact when you copy the project onto your machine.
"""

import os
import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

# ---------------------------------------------------------------------------
# PATH SETUP (do not need to edit, unless you move this file out of
# notebooks/ — in that case, just point PROJECT_ROOT at your project folder
# directly, e.g. PROJECT_ROOT = r"C:\Users\YourName\diabetes_project")
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

DATA_PATH = os.path.join(DATA_DIR, "diabetes_binary_health_indicators_BRFSS2015.csv")

print(f"Project root resolved to: {PROJECT_ROOT}")
print(f"Reading data from:        {DATA_PATH}\n")

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("1. SHAPE")
print("=" * 70)
print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")

print("\n" + "=" * 70)
print("2. COLUMN NAMES & DTYPES")
print("=" * 70)
print(df.dtypes)

print("\n" + "=" * 70)
print("3. MISSING VALUES")
print("=" * 70)
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values (NaN) found.")

print("\n" + "=" * 70)
print("4. DUPLICATE ROWS")
print("=" * 70)
dupes = df.duplicated().sum()
print(f"Exact duplicate rows: {dupes:,} ({dupes/len(df)*100:.2f}% of data)")

print("\n" + "=" * 70)
print("5. TARGET CLASS BALANCE - Diabetes_binary")
print("=" * 70)
counts = df["Diabetes_binary"].value_counts().sort_index()
pct = df["Diabetes_binary"].value_counts(normalize=True).sort_index() * 100
balance_df = pd.DataFrame({"count": counts, "percent": pct.round(2)})
balance_df.index = ["0 = No Diabetes", "1 = Diabetes/Prediabetes"]
print(balance_df)
imbalance_ratio = counts[0] / counts[1]
print(f"\nImbalance ratio (majority:minority) = {imbalance_ratio:.2f} : 1")

print("\n" + "=" * 70)
print("6. UNIQUE VALUE COUNTS PER COLUMN (checking binary vs ordinal vs continuous)")
print("=" * 70)
for col in df.columns:
    nunique = df[col].nunique()
    sample_vals = sorted(df[col].unique())[:8]
    print(f"{col:25s} | unique={nunique:4d} | sample values: {sample_vals}")

print("\n" + "=" * 70)
print("7. DESCRIPTIVE STATISTICS (full)")
print("=" * 70)
print(df.describe().T)

print("\n" + "=" * 70)
print("8. OUT-OF-RANGE / SUSPICIOUS VALUE CHECKS")
print("=" * 70)
checks = {
    "BMI > 80 or < 10": ((df["BMI"] > 80) | (df["BMI"] < 10)).sum(),
    "MentHlth > 30 (should be days, max 30)": (df["MentHlth"] > 30).sum(),
    "PhysHlth > 30": (df["PhysHlth"] > 30).sum(),
    "Age outside 1-13 (BRFSS age bracket code)": ((df["Age"] < 1) | (df["Age"] > 13)).sum(),
    "Education outside 1-6": ((df["Education"] < 1) | (df["Education"] > 6)).sum(),
    "Income outside 1-8": ((df["Income"] < 1) | (df["Income"] > 8)).sum(),
}
for k, v in checks.items():
    print(f"{k:50s}: {v}")

print("\n" + "=" * 70)
print("9. MEMORY USAGE")
print("=" * 70)
print(f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB in memory")

# Save a summary text file for reuse in the report
os.makedirs(OUT_DIR, exist_ok=True)
summary_path = os.path.join(OUT_DIR, "eda_summary.txt")
with open(summary_path, "w") as f:
    f.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")
    f.write(f"Missing values total: {missing.sum()}\n")
    f.write(f"Duplicate rows: {dupes} ({dupes/len(df)*100:.2f}%)\n")
    f.write(f"Class balance: {dict(counts)}\n")
    f.write(f"Imbalance ratio: {imbalance_ratio:.2f}:1\n")

print(f"\nEDA complete. Summary saved to {summary_path}")
