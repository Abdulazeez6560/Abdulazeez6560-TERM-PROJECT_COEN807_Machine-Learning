# Abdulazeez6560-TERM-PROJECT_COEN807_Machine-Learning
Term Project
## How to Reproduce (Step by Step)

### 1. Install Python dependencies

Open a terminal (or VS Code's integrated terminal) in the project root
folder and run:

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the pipeline in numeric order

```bash
python notebooks/01_eda.py
python notebooks/02_preprocessing.py
python notebooks/03_feature_engineering.py
python notebooks/04_eda_visuals.py
python notebooks/05_train_test_split.py
python notebooks/06_model_logistic_regression.py
python notebooks/07_model_random_forest.py
python notebooks/08_model_comparison.py
```

Each script reads from and writes to the shared `data/`, `figures/`,
`outputs/`, and `models/` folders, so they must be run in this order the
first time (each one depends on a file the previous one created).

**Runtime note:** Step 7 (Random Forest) is the slowest step, since it
performs a 5-fold cross-validated randomized hyperparameter search over
~183,000 training rows. Expect this single script to take roughly 5 to 15
minutes depending on your machine's CPU. This is normal; let it finish.
All other scripts complete in well under a minute each.

### 3. (Optional) Run from VS Code directly

If you prefer to run these as VS Code "Run Python File" or in the
interactive window rather than the terminal, that also works without any
changes, for the same reason described above: the path resolution is
based on the file's own location, not on your terminal's current working
directory.

## Methodology Summary

| Stage | Key decisions |
|---|---|
| Preprocessing | Dropped 24,206 exact duplicate rows (9.54%) to reduce train/test leakage risk. Verified no hidden sentinel-code missingness. BMI outliers winsorized (1st/99th percentile), not dropped. |
| Feature engineering | Age binned into 5 clinically meaningful groups. 3 interaction terms added (BMI x HighBP, GenHlth x PhysHlth, Inactivity x BMI), each clinically justified - see comments in `03_feature_engineering.py`. |
| Train/test split | Single stratified 80/20 split, generated once (`05_train_test_split.py`) and reused identically by both models for a fair comparison. Random state fixed at 42 throughout. |
| Imbalance handling | `class_weight="balanced"` in both Logistic Regression and Random Forest, re-weighting the loss function inversely proportional to class frequency. |
| Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC all reported; F1 used as the primary model-selection metric given class imbalance. 5-fold stratified cross-validation used for hyperparameter tuning on the training set only; test set touched once, at the end, per model. |

## Headline Results (Held-Out Test Set, n = 45,895)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Majority-class baseline | 0.847 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.715 | 0.321 | **0.769** | 0.453 | **0.814** |
| Random Forest | **0.754** | **0.347** | 0.688 | **0.461** | 0.813 |

No single model dominates on every metric: Logistic Regression achieves
higher Recall and a marginally higher ROC-AUC, while Random Forest
achieves higher Accuracy, Precision, and F1-Score. This trade-off, and
which metric should be prioritised for a public-health screening tool of
this kind, is discussed at length in the technical report.

## Why Random Forest Instead of a Single Decision Tree

A single Decision Tree was considered but not used as the second model.
Random Forest was chosen instead because averaging predictions across
many trees, each trained on a bootstrap-resampled subset of the data and
a random subset of features at each split, produces materially more
stable, less variance-prone predictions than any single tree, while
still providing a feature importance ranking as an interpretability
angle distinct from Logistic Regression's coefficients.

## A Note on Model File Size

`models/random_forest.joblib` is approximately 140 MB, since it contains
200 fully-grown decision trees, which exceeds GitHub's 100 MB single-file
limit. It is excluded from this repository via `.gitignore`. It can be
regenerated exactly by running `07_model_random_forest.py`, using the
hyperparameters saved in `outputs/rf_best_params.json`.

## Software Requirements

See `requirements.txt`. This project was developed and verified against:
Python 3.11, pandas 3.0, numpy 2.4, scikit-learn 1.8, matplotlib 3.10,
seaborn 0.13, joblib 1.5. Minor version differences should not affect
reproducibility of the reported results.

## Author

Abdulazeez Lawali | P25EGCP8044 |
MSc ai, Department of Computer Engineering, Ahmadu Bello University, Zaria
COEN807 Term Project, June 2026

## Data Citation

CDC Behavioral Risk Factor Surveillance System (BRFSS), 2015. Diabetes
Health Indicators Dataset, as released and cleaned for public use via
Kaggle by Alex Teboul (`alexteboul/diabetes-health-indicators-dataset`),
originally sourced from the U.S. Centers for Disease Control and
Prevention's annual telephone health survey.
