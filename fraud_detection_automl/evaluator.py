"""
evaluator.py — Final model evaluation on the held-out test set.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score,
)

from fraud_detection_automl.config import FRAUD_THRESHOLD
from fraud_detection_automl.logger import get_logger

logger = get_logger("evaluator")


class ModelEvaluator:
    """Evaluate a trained model and collect all metrics / curves."""

    def __init__(self, model, threshold: float = FRAUD_THRESHOLD):
        self.model     = model
        self.threshold = threshold

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        """
        Run full evaluation.

        Returns
        -------
        dict with keys: metrics, report, confusion_matrix,
                        roc_curve, pr_curve
        """
        y_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred  = (y_proba >= self.threshold).astype(int)

        # ── Scalar metrics ────────────────────────────────────────────────────
        metrics = {
            "roc_auc":       round(roc_auc_score(y_test, y_proba),           4),
            "avg_precision": round(average_precision_score(y_test, y_proba), 4),
            "threshold":     self.threshold,
        }

        report_dict = classification_report(
            y_test, y_pred,
            target_names=["Legitimate", "Fraud"],
            output_dict=True,
            zero_division=0,
        )
        metrics.update({
            "accuracy":  round(report_dict["accuracy"],                4),
            "precision": round(report_dict["Fraud"]["precision"],      4),
            "recall":    round(report_dict["Fraud"]["recall"],         4),
            "f1":        round(report_dict["Fraud"]["f1-score"],       4),
        })

        # ── Curves ────────────────────────────────────────────────────────────
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_proba)
        prec, rec, pr_thresholds = precision_recall_curve(y_test, y_proba)

        result = {
            "metrics":          metrics,
            "report":           classification_report(
                                    y_test, y_pred,
                                    target_names=["Legitimate", "Fraud"],
                                    zero_division=0,
                                ),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "roc_curve":        {"fpr": fpr, "tpr": tpr, "thresholds": roc_thresholds},
            "pr_curve":         {"precision": prec, "recall": rec, "thresholds": pr_thresholds},
            "y_proba":          y_proba,
            "y_pred":           y_pred,
            "y_test":           y_test,
        }

        logger.info("Test evaluation complete:")
        for k, v in metrics.items():
            logger.info("  %-18s %s", k, v)

        return result

    def tune_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        metric: str = "f1",
    ) -> float:
        """
        Find the probability threshold that maximises `metric` on the
        validation set.

        Parameters
        ----------
        metric : "f1" | "precision" | "recall"

        Returns
        -------
        Optimal threshold (float)
        """
        from sklearn.metrics import f1_score, precision_score, recall_score

        metric_fn = {"f1": f1_score, "precision": precision_score, "recall": recall_score}[metric]
        y_proba   = self.model.predict_proba(X_val)[:, 1]

        best_thresh, best_score = 0.5, 0.0
        for t in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_proba >= t).astype(int)
            score  = metric_fn(y_val, y_pred, zero_division=0)
            if score > best_score:
                best_score  = score
                best_thresh = t

        logger.info(
            "Optimal threshold (max %s): %.2f  (score=%.4f)",
            metric, best_thresh, best_score,
        )
        self.threshold = best_thresh
        return best_thresh
