"""
automl.py — End-to-end AutoML engine: train, tune, evaluate, select best model.
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
)
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
    accuracy_score, average_precision_score,
)

from fraud_detection_automl.config import (
    CV_FOLDS, SCORING_METRIC, N_ITER_RANDOM, RANDOM_SEED
)
from fraud_detection_automl.models import CANDIDATE_MODELS
from fraud_detection_automl.logger import get_logger

logger = get_logger("automl")


class AutoMLEngine:
    """
    Trains every candidate model, tunes hyperparameters, and selects the best.
    """

    def __init__(self, search_strategy: str = "random"):
        """
        Parameters
        ----------
        search_strategy : "grid" | "random"
        """
        self.search_strategy = search_strategy
        self.results: list[dict] = []
        self.best_model_name: str | None = None
        self.best_model = None
        self.best_score: float = -np.inf

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _tune(self, name: str, model, params: dict, X_train, y_train):
        """Run hyperparameter search and return the best estimator."""
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

        if self.search_strategy == "grid":
            searcher = GridSearchCV(
                model, params, cv=cv,
                scoring=SCORING_METRIC, n_jobs=-1, refit=True,
            )
        else:
            searcher = RandomizedSearchCV(
                model, params, cv=cv,
                scoring=SCORING_METRIC, n_iter=N_ITER_RANDOM,
                n_jobs=-1, refit=True, random_state=RANDOM_SEED,
            )

        searcher.fit(X_train, y_train)
        logger.info(
            "[%s] Best CV %s = %.4f | params = %s",
            name, SCORING_METRIC, searcher.best_score_, searcher.best_params_,
        )
        return searcher.best_estimator_, searcher.best_score_, searcher.best_params_

    @staticmethod
    def _evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
        """Compute a full set of classification metrics."""
        y_pred  = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        return {
            "accuracy":          round(accuracy_score(y, y_pred),          4),
            "precision":         round(precision_score(y, y_pred,          zero_division=0), 4),
            "recall":            round(recall_score(y, y_pred,             zero_division=0), 4),
            "f1":                round(f1_score(y, y_pred,                 zero_division=0), 4),
            "roc_auc":           round(roc_auc_score(y, y_proba),          4),
            "avg_precision":     round(average_precision_score(y, y_proba), 4),
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
    ) -> pd.DataFrame:
        """
        Train and tune all candidate models.

        Returns
        -------
        pd.DataFrame with one row per model, sorted by validation F1.
        """
        logger.info(
            "AutoML started — strategy=%s  candidates=%d",
            self.search_strategy, len(CANDIDATE_MODELS),
        )

        for name, cfg in CANDIDATE_MODELS.items():
            logger.info("--- Training: %s ---", name)
            t0 = time.time()

            try:
                best_est, cv_score, best_params = self._tune(
                    name, cfg["model"], cfg["params"], X_train, y_train
                )
                val_metrics = self._evaluate(best_est, X_val, y_val)
                elapsed = round(time.time() - t0, 2)

                row = {
                    "model":       name,
                    "cv_score":    round(cv_score, 4),
                    "best_params": best_params,
                    "train_time":  elapsed,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    "estimator":   best_est,
                }
                self.results.append(row)

                logger.info(
                    "[%s] val_f1=%.4f  val_roc_auc=%.4f  time=%.1fs",
                    name, val_metrics["f1"], val_metrics["roc_auc"], elapsed,
                )

                # Track best
                if val_metrics[SCORING_METRIC] > self.best_score:
                    self.best_score      = val_metrics[SCORING_METRIC]
                    self.best_model_name = name
                    self.best_model      = best_est

            except Exception as exc:
                logger.error("[%s] Failed: %s", name, exc, exc_info=True)

        results_df = (
            pd.DataFrame(self.results)
            .sort_values(f"val_{SCORING_METRIC}", ascending=False)
            .reset_index(drop=True)
        )

        logger.info(
            "AutoML complete. Best model: %s  (val_%s=%.4f)",
            self.best_model_name, SCORING_METRIC, self.best_score,
        )
        return results_df

    def get_leaderboard(self) -> pd.DataFrame:
        """Return a clean leaderboard (no estimator column)."""
        df = pd.DataFrame(self.results)
        if df.empty:
            return df
        display_cols = [
            "model", "cv_score", "train_time",
            "val_accuracy", "val_precision", "val_recall",
            "val_f1", "val_roc_auc", "val_avg_precision",
        ]
        return (
            df[[c for c in display_cols if c in df.columns]]
            .sort_values("val_f1", ascending=False)
            .reset_index(drop=True)
        )
