"""
models.py — Model definitions and hyperparameter search spaces for AutoML.
"""

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm             import SVC
from xgboost                 import XGBClassifier
from sklearn.ensemble        import IsolationForest

from fraud_detection_automl.config import RANDOM_SEED

# ── Candidate models with their hyperparameter grids ─────────────────────────

CANDIDATE_MODELS = {
    "LogisticRegression": {
        "model": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced"
        ),
        "params": {
            "C":       [0.01, 0.1, 1, 10, 100],
            "solver":  ["lbfgs", "liblinear"],
            "penalty": ["l2"],
        },
    },
    "DecisionTree": {
        "model": DecisionTreeClassifier(
            random_state=RANDOM_SEED, class_weight="balanced"
        ),
        "params": {
            "max_depth":        [3, 5, 10, None],
            "min_samples_split":[2, 5, 10],
            "criterion":        ["gini", "entropy"],
        },
    },
    "RandomForest": {
        "model": RandomForestClassifier(
            random_state=RANDOM_SEED, n_jobs=-1, class_weight="balanced"
        ),
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth":    [5, 10, 20, None],
            "max_features": ["sqrt", "log2"],
        },
    },
    "GradientBoosting": {
        "model": GradientBoostingClassifier(random_state=RANDOM_SEED),
        "params": {
            "n_estimators":  [100, 200],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "max_depth":     [3, 5, 7],
            "subsample":     [0.8, 1.0],
        },
    },
    "XGBoost": {
        "model": XGBClassifier(
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            use_label_encoder=False,
            n_jobs=-1,
        ),
        "params": {
            "n_estimators":  [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth":     [3, 5, 7],
            "subsample":     [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "scale_pos_weight": [1, 5, 10],
        },
    },
    "SVM": {
        "model": SVC(
            probability=True, random_state=RANDOM_SEED, class_weight="balanced"
        ),
        "params": {
            "C":      [0.1, 1, 10],
            "kernel": ["rbf", "linear"],
            "gamma":  ["scale", "auto"],
        },
    },
}

# ── Anomaly detector (unsupervised baseline) ──────────────────────────────────

def get_isolation_forest() -> IsolationForest:
    return IsolationForest(
        n_estimators=100,
        contamination=0.02,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
