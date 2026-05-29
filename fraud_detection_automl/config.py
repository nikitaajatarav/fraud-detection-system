"""
config.py — Central configuration for the Fraud Detection AutoML system.
"""

import os

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
REPORT_DIR      = os.path.join(BASE_DIR, "reports")
LOG_DIR         = os.path.join(BASE_DIR, "logs")

for _dir in (DATA_DIR, MODEL_DIR, REPORT_DIR, LOG_DIR):
    os.makedirs(_dir, exist_ok=True)

# ── Data ─────────────────────────────────────────────────────────────────────
TARGET_COLUMN   = "Class"          # 0 = legitimate, 1 = fraud
TEST_SIZE       = 0.20
VAL_SIZE        = 0.10             # fraction of training set used for validation
CV_FOLDS        = 5

# ── Preprocessing ────────────────────────────────────────────────────────────
SCALER          = "standard"       # "standard" | "minmax"
HANDLE_IMBALANCE = True            # apply SMOTE
PCA_COMPONENTS  = None             # None = disabled, int = number of components

# ── AutoML ───────────────────────────────────────────────────────────────────
SCORING_METRIC  = "f1"             # primary metric for model selection
N_ITER_RANDOM   = 20               # iterations for RandomizedSearchCV

# ── Fraud threshold ──────────────────────────────────────────────────────────
FRAUD_THRESHOLD = 0.50             # probability threshold for fraud alert

# ── API ──────────────────────────────────────────────────────────────────────
API_HOST        = "0.0.0.0"
API_PORT        = 8000
