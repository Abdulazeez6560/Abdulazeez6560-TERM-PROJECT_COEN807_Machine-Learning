"""
07_model_random_forest.py
Step 5/6/7 (part 2 of 2): Build, tune, and evaluate Random Forest.

Random Forest's role in this two-model comparison: it captures non-linear
relationships and feature interactions automatically (unlike Logistic
Regression, which needed hand-crafted interaction terms in 03_feature_
engineering.py), and provides feature importance as an alternative lens
to Logistic Regression's coefficients. It was chosen over a single
Decision Tree because averaging across many bootstrap-trained trees
gives materially more stable, less variance-prone predictions than any
one tree, at a modest cost to direct interpretability (see report).

No feature scaling needed - tree-based splits are scale-invariant, so
the RAW (unscaled) train/test split is used directly, unlike the
Logistic Regression script.

Class imbalance (84.7% / 15.3%) is handled using class_weight="balanced",
consistent with the Logistic Regression script, for a fair comparison.

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
    python notebooks/07_model_random_forest.py
Run AFTER 05_train_test_split.py. Can run independently of (after) the
Logistic Regression script, since it reads the same shared train/test
split directly from disk.

NOTE ON RUNTIME: RandomizedSearchCV over ~183,000 training rows with a
Random Forest involves up to 50 individual tree-ensemble fits (n_iter=10
candidates x cv=5 folds), each of which can take 10-20+ seconds depending
on your machine. Expect this script to take roughly 5-15 minutes on a
typical laptop (faster with more CPU cores, since n_jobs=-1 is used
inside the RandomForestClassifier itself). This is normal and expected;
do not interrupt it partway through. If you want a quicker run while
you are first testing that everything works end to end, you can
temporarily reduce n_iter (e.g. to 4) and cv n_splits (e.g. to 3) in the
code below, then restore the original values for your final, reported
results.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

RANDOM_STATE = 42
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
for d in (FIG_DIR, OUT_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Load the SAME fixed train/test split used by Logistic Regression
# ---------------------------------------------------------------------------
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze()
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()
with open(os.path.join(DATA_DIR, "feature_columns.json")) as f:
    feature_cols = json.load(f)

print(f"Train: {X_train.shape} | Test: {X_test.shape}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# RandomizedSearchCV instead of GridSearchCV: Random Forest has a larger
# hyperparameter space, so randomized search covers it more efficiently
# within a reasonable compute budget - a deliberate, justifiable choice,
# discussed further in the technical report.
param_dist = {
    "n_estimators": [100, 150, 200],
    "max_depth": [10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}

print("\n" + "=" * 70)
print("Random Forest with class_weight='balanced'")
print("=" * 70)

search = RandomizedSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    param_distributions=param_dist, n_iter=10, scoring="f1", cv=cv,
    random_state=RANDOM_STATE, n_jobs=1, verbose=1
)
search.fit(X_train, y_train)
print(f"Best params: {search.best_params_} | Best CV F1: {search.best_score_:.4f}")

model = search.best_estimator_
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

results = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
    "pr_auc": float(average_precision_score(y_test, y_proba)),
}
print(f"\nTest set results: {results}")

# ---------------------------------------------------------------------------
# Feature importance (Random Forest's interpretability angle)
# ---------------------------------------------------------------------------
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print(f"\nTop 10 features by importance:")
print(importance_df.head(10).to_string(index=False))
importance_df.to_csv(os.path.join(OUT_DIR, "rf_feature_importance.csv"), index=False)

# ---------------------------------------------------------------------------
# Confusion matrix figure
# ---------------------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
            xticklabels=["No Diabetes", "Diabetes"],
            yticklabels=["No Diabetes", "Diabetes"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Random Forest Confusion Matrix\n(class_weight='balanced', test set n={len(y_test):,})",
             fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "09_rf_confusion_matrix.png"), bbox_inches="tight")
plt.close()
print(f"\nSaved confusion matrix figure.")

# ---------------------------------------------------------------------------
# Feature importance plot
# ---------------------------------------------------------------------------
top10_imp = importance_df.head(10).sort_values("importance")
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top10_imp["feature"], top10_imp["importance"], color="#55A868",
        edgecolor="black", linewidth=0.5)
ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)")
ax.set_title("Top 10 Predictors - Random Forest", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "10_rf_feature_importance.png"), bbox_inches="tight")
plt.close()
print(f"Saved feature importance plot.")

# ---------------------------------------------------------------------------
# Save model, results, classification report
# ---------------------------------------------------------------------------
joblib.dump(model, os.path.join(MODEL_DIR, "random_forest.joblib"))

with open(os.path.join(OUT_DIR, "rf_results.json"), "w") as f:
    json.dump(results, f, indent=2)

with open(os.path.join(OUT_DIR, "rf_best_params.json"), "w") as f:
    json.dump(search.best_params_, f, indent=2, default=str)

with open(os.path.join(OUT_DIR, "rf_classification_report.txt"), "w") as f:
    f.write("=== Random Forest, class_weight='balanced' ===\n")
    f.write(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

print(f"\nModel saved to {MODEL_DIR}/random_forest.joblib")
print(f"All Random Forest outputs saved to {OUT_DIR}/")
print("Random Forest complete.")
