"""
06_model_logistic_regression.py
Step 5/6/7 (part 1 of 2): Build, tune, and evaluate Logistic Regression.

Logistic Regression is the INTERPRETABLE baseline in this two-model
comparison - its value is in transparent, directly-interpretable
coefficients (odds ratios), not necessarily top raw performance. This
role is explicitly discussed in the technical report.

Class imbalance (84.7% / 15.3%) is handled using class_weight="balanced",
which re-weights the loss function inversely proportional to class
frequency during training. No synthetic oversampling (e.g. SMOTE) is
used in this version of the project, to keep the pipeline simple and
because class-weighting alone is sufficient to produce a usable,
honestly-evaluated model for a two-model comparison.

5-fold stratified cross-validation on the training set is used for
hyperparameter tuning (regularization strength C). Final evaluation is
on the held-out test set only, once, after tuning is complete.

Diabetes Risk Classification - CDC Diabetes Health Indicators (BRFSS 2015)
COEN807 Term Project

HOW TO RUN
----------
    python notebooks/06_model_logistic_regression.py
Run AFTER 05_train_test_split.py.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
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
# Load the fixed train/test split (shared across both models)
# ---------------------------------------------------------------------------
X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze()
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()
with open(os.path.join(DATA_DIR, "feature_columns.json")) as f:
    feature_cols = json.load(f)

print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# ---------------------------------------------------------------------------
# Scale features - REQUIRED for Logistic Regression (distance/gradient
# based) but NOT for the tree-based Random Forest model, which is why
# scaling is done locally in this script rather than in a shared
# preprocessing step.
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # fit on train ONLY, transform test

# ===========================================================================
# Hyperparameter tuning: regularization strength C
# ===========================================================================
print("\n" + "=" * 70)
print("Logistic Regression with class_weight='balanced'")
print("=" * 70)

param_grid = {"C": [0.01, 0.05, 0.1, 0.3, 1, 3, 10]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid = GridSearchCV(
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
    param_grid, scoring="f1", cv=cv, n_jobs=-1
)
grid.fit(X_train_scaled, y_train)
print(f"Best C: {grid.best_params_} | Best CV F1: {grid.best_score_:.4f}")

model = grid.best_estimator_
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

results = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
    "pr_auc": float(average_precision_score(y_test, y_proba)),
    "best_C": grid.best_params_["C"],
}
print(f"\nTest set results: {results}")

# ---------------------------------------------------------------------------
# Coefficient interpretation (the KEY value-add of Logistic Regression)
# ---------------------------------------------------------------------------
coef_df = pd.DataFrame({
    "feature": feature_cols,
    "coefficient": model.coef_[0],
    "odds_ratio": np.exp(model.coef_[0])
}).sort_values("coefficient", key=abs, ascending=False)

print(f"\nTop 10 features by |coefficient|:")
print(coef_df.head(10).to_string(index=False))

coef_df.to_csv(os.path.join(OUT_DIR, "logreg_coefficients.csv"), index=False)

# ---------------------------------------------------------------------------
# Confusion matrix figure
# ---------------------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Diabetes", "Diabetes"],
            yticklabels=["No Diabetes", "Diabetes"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Logistic Regression Confusion Matrix\n(class_weight='balanced', test set n={len(y_test):,})",
             fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "07_logreg_confusion_matrix.png"), bbox_inches="tight")
plt.close()
print(f"\nSaved confusion matrix figure.")

# ---------------------------------------------------------------------------
# Coefficient plot (top 10, signed)
# ---------------------------------------------------------------------------
top10 = coef_df.head(10).sort_values("coefficient")
fig, ax = plt.subplots(figsize=(8, 6))
colors_c = ["#C44E52" if v > 0 else "#4C72B0" for v in top10["coefficient"]]
ax.barh(top10["feature"], top10["coefficient"], color=colors_c, edgecolor="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Logistic Regression Coefficient (standardized features)")
ax.set_title("Top 10 Predictors - Logistic Regression", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "08_logreg_coefficients.png"), bbox_inches="tight")
plt.close()
print(f"Saved coefficient plot.")

# ---------------------------------------------------------------------------
# Save model, scaler, results, classification report
# ---------------------------------------------------------------------------
joblib.dump(model, os.path.join(MODEL_DIR, "logistic_regression.joblib"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "logreg_scaler.joblib"))

with open(os.path.join(OUT_DIR, "logreg_results.json"), "w") as f:
    json.dump(results, f, indent=2)

with open(os.path.join(OUT_DIR, "logreg_classification_report.txt"), "w") as f:
    f.write("=== Logistic Regression, class_weight='balanced' ===\n")
    f.write(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

print(f"\nModel saved to {MODEL_DIR}/logistic_regression.joblib")
print(f"All Logistic Regression outputs saved to {OUT_DIR}/")
print("Logistic Regression complete.")
