"""
05_train_test_split.py
Step 5 (part 1): Create the stratified train/test split used by BOTH models.

This script is run ONCE. Both subsequent model scripts (Logistic Regression,
Random Forest) load the SAME split from disk, so results are directly,
fairly comparable.

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
    python notebooks/05_train_test_split.py
Run AFTER 03_feature_engineering.py.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

IN_PATH = os.path.join(DATA_DIR, "diabetes_features.csv")
RANDOM_STATE = 42

df = pd.read_csv(IN_PATH)

# ---------------------------------------------------------------------------
# Define the final feature set used for modeling.
# ---------------------------------------------------------------------------
# Drop: AgeGroup (string label, superseded by the dummy columns), original
#       'Age' raw code is KEPT (useful ordinal signal, especially for the
#       tree-based model which does not require linearity), raw 'BMI' is
#       dropped in favour of 'BMI_capped' to avoid redundant near-duplicate
#       information, 'Age_midpoint' is dropped as it was only an
#       intermediate helper column used to build AgeGroup.
drop_cols = ["AgeGroup", "BMI", "Age_midpoint", "Diabetes_binary"]
feature_cols = [c for c in df.columns if c not in drop_cols]

X = df[feature_cols].copy()
y = df["Diabetes_binary"].copy()

print(f"Feature matrix shape: {X.shape}")
print(f"Features used ({len(feature_cols)}):")
for c in feature_cols:
    print(f"  - {c}")

# ---------------------------------------------------------------------------
# Stratified 80/20 train/test split - stratify on target to preserve the
# 84.7/15.3 class ratio in both sets (critical given the imbalance).
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print(f"\nTrain shape: {X_train.shape}  |  Test shape: {X_test.shape}")
print(f"\nTrain class balance:\n{y_train.value_counts(normalize=True).round(4) * 100}")
print(f"\nTest class balance:\n{y_test.value_counts(normalize=True).round(4) * 100}")

# Save splits to disk so every model script loads the identical data
X_train.to_csv(os.path.join(DATA_DIR, "X_train.csv"), index=False)
X_test.to_csv(os.path.join(DATA_DIR, "X_test.csv"), index=False)
y_train.to_csv(os.path.join(DATA_DIR, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(DATA_DIR, "y_test.csv"), index=False)

with open(os.path.join(DATA_DIR, "feature_columns.json"), "w") as f:
    json.dump(feature_cols, f, indent=2)

print(f"\nSaved X_train.csv, X_test.csv, y_train.csv, y_test.csv, feature_columns.json")
print(f"Random state used throughout project: {RANDOM_STATE}")
