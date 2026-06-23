"""
03_feature_engineering.py
Step 4 of the ML lifecycle: Feature engineering.

Engineering choices (each clinically/epidemiologically motivated - see report):

1. Age binning: collapse 13 BRFSS age brackets into clinically meaningful
   life-stage groups. Diabetes risk does not rise linearly with the raw
   BRFSS code; it rises sharply after roughly 45 (CDC/ADA screening guidance
   already uses 45 as a risk-screening threshold), so coarse bins capture
   this non-linearity better than the raw ordinal code while reducing
   sparsity in the older brackets.

2. BMI x HighBP interaction: obesity and hypertension are independently
   established diabetes risk factors, but their COMBINED presence is a
   core feature of metabolic syndrome and carries materially higher risk
   than either alone - a relationship a linear model cannot capture
   without an explicit interaction term.

3. GenHlth x PhysHlth interaction: self-reported general health and
   physical-unhealthy-days both proxy overall health burden, but a person
   reporting poor general health AND many physically unhealthy days
   represents a compounding signal distinct from either alone (e.g.
   someone with poor GenHlth but 0 unhealthy days may be reporting a
   stable chronic condition rather than acute decline).

4. PhysActivity x BMI interaction: physical inactivity compounds the
   diabetes risk associated with high BMI (sedentary obesity is a
   distinct and well-documented higher-risk profile vs. active obesity).

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
    python notebooks/03_feature_engineering.py
Run AFTER 02_preprocessing.py.
"""

import os
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

IN_PATH = os.path.join(DATA_DIR, "diabetes_clean.csv")
OUT_PATH = os.path.join(DATA_DIR, "diabetes_features.csv")
LOG_PATH = os.path.join(OUT_DIR, "feature_engineering_log.txt")

log_lines = []
def log(msg):
    print(msg)
    log_lines.append(str(msg))

df = pd.read_csv(IN_PATH)
log(f"Input shape: {df.shape}")

# ---------------------------------------------------------------------------
# 1. Age binning
# ---------------------------------------------------------------------------
# BRFSS Age codes (1-13) map to real age brackets as follows:
#  1:18-24  2:25-29  3:30-34  4:35-39  5:40-44  6:45-49  7:50-54  8:55-59
#  9:60-64  10:65-69 11:70-74 12:75-79 13:80+
log(f"\n[1] Age binning")
age_code_to_midpoint = {
    1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52, 8: 57,
    9: 62, 10: 67, 11: 72, 12: 77, 13: 80
}
df["Age_midpoint"] = df["Age"].map(age_code_to_midpoint)

def bin_age(code):
    if code <= 4:        # 18-39
        return "18-39"
    elif code <= 6:       # 40-49
        return "40-49"
    elif code <= 8:       # 50-59
        return "50-59"
    elif code <= 10:      # 60-69
        return "60-69"
    else:                 # 70+
        return "70+"

df["AgeGroup"] = df["Age"].apply(bin_age)
age_dummies = pd.get_dummies(df["AgeGroup"], prefix="AgeGroup", drop_first=True).astype(int)
df = pd.concat([df, age_dummies], axis=1)
log(f"    Created 'AgeGroup' (5 bins: 18-39, 40-49, 50-59, 60-69, 70+)")
log(f"    One-hot encoded into {age_dummies.shape[1]} dummy columns (drop_first=True)")
log(f"    Distribution:\n{df['AgeGroup'].value_counts().sort_index()}")

# ---------------------------------------------------------------------------
# 2. BMI x HighBP interaction
# ---------------------------------------------------------------------------
log(f"\n[2] BMI x HighBP interaction")
df["BMI_HighBP_interaction"] = df["BMI_capped"] * df["HighBP"]
log(f"    Created 'BMI_HighBP_interaction' = BMI_capped * HighBP")
log(f"    Rationale: captures compounding metabolic-syndrome risk of")
log(f"    co-occurring obesity and hypertension, not additive alone.")

# ---------------------------------------------------------------------------
# 3. GenHlth x PhysHlth interaction
# ---------------------------------------------------------------------------
log(f"\n[3] GenHlth x PhysHlth interaction")
df["GenHlth_PhysHlth_interaction"] = df["GenHlth"] * df["PhysHlth"]
log(f"    Created 'GenHlth_PhysHlth_interaction' = GenHlth * PhysHlth")
log(f"    Rationale: compounding health-burden signal distinct from either")
log(f"    self-reported health or unhealthy-days count alone.")

# ---------------------------------------------------------------------------
# 4. PhysActivity x BMI interaction (sedentary obesity proxy)
# ---------------------------------------------------------------------------
log(f"\n[4] PhysActivity x BMI interaction")
df["Inactive_BMI_interaction"] = (1 - df["PhysActivity"]) * df["BMI_capped"]
log(f"    Created 'Inactive_BMI_interaction' = (1 - PhysActivity) * BMI_capped")
log(f"    Rationale: isolates the 'sedentary obesity' risk profile -")
log(f"    physically inactive AND high BMI - rather than treating")
log(f"    inactivity and BMI as independent additive effects.")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
log(f"\n[5] Final feature set")
log(f"    Final shape: {df.shape}")
new_cols = ["AgeGroup"] + list(age_dummies.columns) + [
    "BMI_HighBP_interaction", "GenHlth_PhysHlth_interaction", "Inactive_BMI_interaction"
]
log(f"    New engineered columns: {new_cols}")

df.to_csv(OUT_PATH, index=False)
log(f"\nFeature-engineered dataset saved to: {OUT_PATH}")

os.makedirs(OUT_DIR, exist_ok=True)
with open(LOG_PATH, "w") as f:
    f.write("\n".join(log_lines))
log(f"Feature engineering log saved to: {LOG_PATH}")
