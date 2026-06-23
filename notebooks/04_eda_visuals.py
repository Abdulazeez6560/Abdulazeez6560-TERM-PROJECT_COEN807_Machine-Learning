"""
04_eda_visuals.py
Supporting visuals for the "Dataset Description and Justification" and
"Data Preprocessing and Feature Engineering" sections of the report.

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
    python notebooks/04_eda_visuals.py
Run AFTER 03_feature_engineering.py.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe for headless/local runs; remove this line if
                        # you want interactive plot windows when running
                        # inside an IDE such as VS Code's interactive window
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.size"] = 11

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

IN_PATH = os.path.join(DATA_DIR, "diabetes_features.csv")

df = pd.read_csv(IN_PATH)

# ---------------------------------------------------------------------------
# 1. Class balance bar chart
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))
counts = df["Diabetes_binary"].value_counts().sort_index()
labels = ["No Diabetes\n(0)", "Diabetes/\nPrediabetes (1)"]
colors = ["#4C72B0", "#C44E52"]
bars = ax.bar(labels, counts.values, color=colors, edgecolor="black", linewidth=0.6)
for bar, count in zip(bars, counts.values):
    pct = count / counts.sum() * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
            f"{count:,}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
ax.set_ylabel("Number of Respondents")
ax.set_title(f"Class Distribution: Diabetes_binary\n(post-deduplication, n={len(df):,})", fontweight="bold")
ax.set_ylim(0, counts.max() * 1.2)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_class_balance.png"), bbox_inches="tight")
plt.close()
print("Saved 01_class_balance.png")

# ---------------------------------------------------------------------------
# 2. BMI distribution by diabetes status
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
for val, label, color in [(0, "No Diabetes", "#4C72B0"), (1, "Diabetes/Prediabetes", "#C44E52")]:
    subset = df[df["Diabetes_binary"] == val]["BMI_capped"]
    ax.hist(subset, bins=40, alpha=0.55, label=label, color=color, density=True)
ax.set_xlabel("BMI (capped at 1st/99th percentile)")
ax.set_ylabel("Density")
ax.set_title("BMI Distribution by Diabetes Status", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_bmi_distribution.png"), bbox_inches="tight")
plt.close()
print("Saved 02_bmi_distribution.png")

# ---------------------------------------------------------------------------
# 3. Diabetes prevalence by age group
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
age_order = ["18-39", "40-49", "50-59", "60-69", "70+"]
prevalence = df.groupby("AgeGroup")["Diabetes_binary"].mean().reindex(age_order) * 100
bars = ax.bar(age_order, prevalence.values, color="#55A868", edgecolor="black", linewidth=0.6)
for bar, val in zip(bars, prevalence.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", va="bottom", fontweight="bold")
ax.set_xlabel("Age Group")
ax.set_ylabel("Diabetes Prevalence (%)")
ax.set_title("Diabetes Prevalence by Age Group", fontweight="bold")
ax.set_ylim(0, prevalence.max() * 1.25)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_prevalence_by_age.png"), bbox_inches="tight")
plt.close()
print("Saved 03_prevalence_by_age.png")

# ---------------------------------------------------------------------------
# 4. Diabetes prevalence by GenHlth (self-reported general health)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
genhlth_labels = {1: "Excellent", 2: "Very Good", 3: "Good", 4: "Fair", 5: "Poor"}
prevalence_gh = df.groupby("GenHlth")["Diabetes_binary"].mean() * 100
prevalence_gh.index = prevalence_gh.index.map(genhlth_labels)
bars = ax.bar(prevalence_gh.index, prevalence_gh.values, color="#DD8452", edgecolor="black", linewidth=0.6)
for bar, val in zip(bars, prevalence_gh.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", va="bottom", fontweight="bold")
ax.set_xlabel("Self-Reported General Health")
ax.set_ylabel("Diabetes Prevalence (%)")
ax.set_title("Diabetes Prevalence by Self-Reported General Health", fontweight="bold")
ax.set_ylim(0, prevalence_gh.max() * 1.25)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_prevalence_by_genhlth.png"), bbox_inches="tight")
plt.close()
print("Saved 04_prevalence_by_genhlth.png")

# ---------------------------------------------------------------------------
# 5. Correlation heatmap (core original features only, for readability)
# ---------------------------------------------------------------------------
core_features = ["Diabetes_binary", "HighBP", "HighChol", "BMI_capped", "Smoker",
                  "Stroke", "HeartDiseaseorAttack", "PhysActivity", "HvyAlcoholConsump",
                  "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Income"]
corr = df[core_features].corr()

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
            annot_kws={"size": 8})
ax.set_title("Correlation Matrix: Core Features vs. Diabetes_binary", fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_correlation_heatmap.png"), bbox_inches="tight")
plt.close()
print("Saved 05_correlation_heatmap.png")

# ---------------------------------------------------------------------------
# 6. Top correlations with target (bar chart, for quick interpretation)
# ---------------------------------------------------------------------------
target_corr = corr["Diabetes_binary"].drop("Diabetes_binary").sort_values()
fig, ax = plt.subplots(figsize=(8, 7))
colors_corr = ["#C44E52" if v > 0 else "#4C72B0" for v in target_corr.values]
ax.barh(target_corr.index, target_corr.values, color=colors_corr, edgecolor="black", linewidth=0.5)
ax.set_xlabel("Pearson Correlation with Diabetes_binary")
ax.set_title("Feature Correlation with Diabetes Status\n(core features, ranked)", fontweight="bold")
ax.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "06_target_correlations.png"), bbox_inches="tight")
plt.close()
print("Saved 06_target_correlations.png")

print("\nAll EDA figures saved to:", FIG_DIR)
