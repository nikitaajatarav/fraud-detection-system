"""
monitor.py — Real-time prediction logging, alerting, and drift detection.
"""

import os
import json
import datetime
import numpy as np
import pandas as pd

from fraud_detection_automl.config import FRAUD_THRESHOLD, LOG_DIR
from fraud_detection_automl.logger import get_logger

logger = get_logger("monitor")

PREDICTION_LOG = os.path.join(LOG_DIR, "predictions.jsonl")


# ── Prediction logger ─────────────────────────────────────────────────────────

def log_prediction(
    transaction_id: str,
    fraud_score: float,
    prediction: int,
    threshold: float = FRAUD_THRESHOLD,
) -> None:
    """Append a prediction record to the JSONL log file."""
    record = {
        "timestamp":      datetime.datetime.utcnow().isoformat(),
        "transaction_id": transaction_id,
        "fraud_score":    round(float(fraud_score), 6),
        "prediction":     int(prediction),
        "threshold":      threshold,
        "alert":          bool(fraud_score >= threshold),
    }
    with open(PREDICTION_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")

    if record["alert"]:
        logger.warning(
            "FRAUD ALERT | tx=%s | score=%.4f | threshold=%.2f",
            transaction_id, fraud_score, threshold,
        )


# ── Alert generator ───────────────────────────────────────────────────────────

def generate_alerts(
    transaction_ids: list[str],
    fraud_scores: np.ndarray,
    threshold: float = FRAUD_THRESHOLD,
) -> pd.DataFrame:
    """
    Return a DataFrame of transactions that exceed the fraud threshold.
    """
    alerts = pd.DataFrame({
        "transaction_id": transaction_ids,
        "fraud_score":    fraud_scores,
        "alert":          fraud_scores >= threshold,
    })
    flagged = alerts[alerts["alert"]].copy()
    logger.info(
        "Alert check: %d / %d transactions flagged (threshold=%.2f).",
        len(flagged), len(alerts), threshold,
    )
    return flagged


# ── Drift detector ────────────────────────────────────────────────────────────

def detect_drift(
    reference_scores: np.ndarray,
    current_scores:   np.ndarray,
    ks_threshold:     float = 0.1,
) -> dict:
    """
    Simple KS-test based drift detection between reference and current
    fraud score distributions.

    Returns
    -------
    dict with keys: statistic, p_value, drift_detected
    """
    from scipy.stats import ks_2samp

    stat, p_value = ks_2samp(reference_scores, current_scores)
    drift = stat > ks_threshold

    result = {
        "ks_statistic":   round(float(stat),     4),
        "p_value":        round(float(p_value),   4),
        "drift_detected": drift,
    }

    if drift:
        logger.warning(
            "WARNING: Concept drift detected! KS=%.4f  p=%.4f", stat, p_value
        )
    else:
        logger.info("No drift detected. KS=%.4f  p=%.4f", stat, p_value)

    return result


# ── Log reader ────────────────────────────────────────────────────────────────

def load_prediction_log() -> pd.DataFrame:
    """Load the prediction log into a DataFrame."""
    if not os.path.exists(PREDICTION_LOG):
        return pd.DataFrame()
    records = []
    with open(PREDICTION_LOG) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)
