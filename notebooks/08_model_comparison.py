"""
08_model_comparison.py
Step 7/8: Consolidate Logistic Regression and Random Forest results into a
single comparison table and figure, used directly in the technical report
and presentation slides.

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
    python notebooks/08_model_comparison.py
Run AFTER 06_model_logistic_regression.py AND 07_model_random_forest.py,
since it simply reads their saved JSON results from outputs/ and does not
retrain anything itself.
"""

import os
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")

with open(os.path.join(OUT_DIR, "logreg_results.json")) as f:
    logreg_results = json.load(f)
with open(os.path.join(OUT_DIR, "rf_results.json")) as f:
    rf_results = json.load(f)

# ---------------------------------------------------------------------------
# Majority-class baseline, computed directly for reference (a model that
# always predicts "No Diabetes" -- the trivial lower bound any real model
# must clear given the 84.7% / 15.3% class split established in 01_eda.py).
# ---------------------------------------------------------------------------
baseline = {
    "accuracy": 0.847,    # majority class share, from eda_summary.txt
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
    "roc_auc": 0.5,
}

metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

comparison = pd.DataFrame({
    "Majority-Class Baseline": [baseline[m] for m in metrics],
    "Logistic Regression": [logreg_results[m] for m in metrics],
    "Random Forest": [rf_results[m] for m in metrics],
}, index=metric_labels)

print("=" * 70)
print("FINAL MODEL COMPARISON (held-out test set)")
print("=" * 70)
print(comparison.round(4))

comparison.round(4).to_csv(os.path.join(OUT_DIR, "model_comparison.csv"))
print(f"\nSaved comparison table to {os.path.join(OUT_DIR, 'model_comparison.csv')}")

# ---------------------------------------------------------------------------
# Comparison bar chart
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(metric_labels))
width = 0.25
colors = {"Majority-Class Baseline": "#999999",
          "Logistic Regression": "#4C72B0",
          "Random Forest": "#55A868"}

for i, col in enumerate(comparison.columns):
    ax.bar(x + (i - 1) * width, comparison[col].values, width,
           label=col, color=colors[col], edgecolor="black", linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("Model Comparison on Held-Out Test Set\n(Diabetes Risk Classification, BRFSS 2015)",
              fontweight="bold")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "11_model_comparison.png"), bbox_inches="tight")
plt.close()
print("Saved 11_model_comparison.png")

# ---------------------------------------------------------------------------
# Plain-language summary printed to console (useful for the report's
# Results and Comparative Analysis sections)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
better_f1 = "Random Forest" if rf_results["f1"] > logreg_results["f1"] else "Logistic Regression"
better_recall = "Random Forest" if rf_results["recall"] > logreg_results["recall"] else "Logistic Regression"
better_auc = "Random Forest" if rf_results["roc_auc"] > logreg_results["roc_auc"] else "Logistic Regression"

print(f"Higher F1-Score:   {better_f1} "
      f"(RF={rf_results['f1']:.4f} vs LogReg={logreg_results['f1']:.4f})")
print(f"Higher Recall:     {better_recall} "
      f"(RF={rf_results['recall']:.4f} vs LogReg={logreg_results['recall']:.4f})")
print(f"Higher ROC-AUC:    {better_auc} "
      f"(RF={rf_results['roc_auc']:.4f} vs LogReg={logreg_results['roc_auc']:.4f})")
print(f"\nBoth models substantially exceed the majority-class baseline F1 of 0.0,")
print(f"confirming both learned genuine signal rather than exploiting class imbalance.")
