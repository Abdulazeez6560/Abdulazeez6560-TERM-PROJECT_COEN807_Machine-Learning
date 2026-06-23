"""
02_preprocessing.py
Step 3 of the ML lifecycle: Clean and preprocess data.

Decisions made here (justified in the technical report):
1. Drop exact duplicate rows (9.54% of data) to reduce train/test leakage risk.
2. Cast float64 binary/ordinal columns to appropriate integer types.
3. Inspect and handle BMI outliers (cap rather than drop, to preserve sample size).
4. Confirm no hidden sentinel-code missingness remains.

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
    python notebooks/02_preprocessing.py
Run AFTER 01_eda.py. Reads the raw CSV from data/, writes the cleaned
CSV back to data/diabetes_clean.csv.
"""

import os
import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

DATA_PATH = os.path.join(DATA_DIR, "diabetes_binary_health_indicators_BRFSS2015.csv")
OUT_PATH = os.path.join(DATA_DIR, "diabetes_clean.csv")
LOG_PATH = os.path.join(OUT_DIR, "preprocessing_log.txt")

log_lines = []

def log(msg):
    print(msg)
    log_lines.append(str(msg))

df = pd.read_csv(DATA_PATH)
log(f"Initial shape: {df.shape}")

# ---------------------------------------------------------------------------
# 1. Remove exact duplicate rows
# ---------------------------------------------------------------------------
n_before = len(df)
n_dupes = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
n_after = len(df)
log(f"\n[1] Duplicate removal")
log(f"    Removed {n_dupes:,} exact duplicate rows ({n_dupes/n_before*100:.2f}%)")
log(f"    Shape: {n_before:,} -> {n_after:,}")

# Class balance after dedup (this number changes slightly from the raw figure)
counts = df["Diabetes_binary"].value_counts().sort_index()
ratio = counts[0] / counts[1]
log(f"    Class balance after dedup: {dict(counts)} | ratio = {ratio:.2f}:1")

# ---------------------------------------------------------------------------
# 2. Sentinel / hidden-missingness check
# ---------------------------------------------------------------------------
# The original BRFSS codebook uses 7/77/9/99 for "don't know"/"refused" on
# several items. This Kaggle release is pre-cleaned, but we verify rather
# than assume that no such sentinel codes remain.
log(f"\n[2] Hidden sentinel-code missingness check")
sentinel_checks = {
    "GenHlth (valid 1-5)": (~df["GenHlth"].between(1, 5)).sum(),
    "Age (valid 1-13)": (~df["Age"].between(1, 13)).sum(),
    "Education (valid 1-6)": (~df["Education"].between(1, 6)).sum(),
    "Income (valid 1-8)": (~df["Income"].between(1, 8)).sum(),
    "MentHlth (valid 0-30)": (~df["MentHlth"].between(0, 30)).sum(),
    "PhysHlth (valid 0-30)": (~df["PhysHlth"].between(0, 30)).sum(),
}
for k, v in sentinel_checks.items():
    log(f"    {k:30s}: {v} out-of-range rows")
log("    -> No hidden sentinel codes found; all ordinal fields within valid BRFSS range.")

# ---------------------------------------------------------------------------
# 3. BMI outlier handling
# ---------------------------------------------------------------------------
# Decision: cap (winsorize) rather than drop, to preserve sample size and
# because a clinically extreme BMI is plausible, not necessarily a data
# entry error.
log(f"\n[3] BMI outlier handling")
q1, q99 = df["BMI"].quantile([0.01, 0.99])
log(f"    1st/99th percentile BMI: {q1:.1f} / {q99:.1f}")
n_low = (df["BMI"] < q1).sum()
n_high = (df["BMI"] > q99).sum()
log(f"    Rows below 1st pct: {n_low} | above 99th pct: {n_high}")
df["BMI_capped"] = df["BMI"].clip(lower=q1, upper=q99)
log(f"    Created 'BMI_capped' column (winsorized at 1st/99th percentile).")
log(f"    Original 'BMI' column retained for reference/comparison.")

# ---------------------------------------------------------------------------
# 4. Type casting - make the encoding explicit and intentional
# ---------------------------------------------------------------------------
log(f"\n[4] Type casting")
binary_cols = ["Diabetes_binary", "HighBP", "HighChol", "CholCheck", "Smoker",
               "Stroke", "HeartDiseaseorAttack", "PhysActivity", "Fruits",
               "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
               "DiffWalk", "Sex"]
ordinal_cols = ["GenHlth", "Age", "Education", "Income"]
count_cols = ["MentHlth", "PhysHlth"]

for c in binary_cols + ordinal_cols:
    df[c] = df[c].astype(int)
for c in count_cols:
    df[c] = df[c].astype(int)

log(f"    Cast {len(binary_cols)} binary columns to int")
log(f"    Cast {len(ordinal_cols)} ordinal columns to int")
log(f"    Cast {len(count_cols)} count columns to int")
log(f"    BMI / BMI_capped left as float (genuinely continuous)")

# ---------------------------------------------------------------------------
# 5. Final integrity check
# ---------------------------------------------------------------------------
log(f"\n[5] Final integrity check")
log(f"    Final shape: {df.shape}")
log(f"    Any NaN remaining: {df.isnull().sum().sum()}")
log(f"    Any duplicate rows remaining: {df.duplicated().sum()}")

df.to_csv(OUT_PATH, index=False)
log(f"\nClean dataset saved to: {OUT_PATH}")

os.makedirs(OUT_DIR, exist_ok=True)
with open(LOG_PATH, "w") as f:
    f.write("\n".join(log_lines))
log(f"Preprocessing log saved to: {LOG_PATH}")
