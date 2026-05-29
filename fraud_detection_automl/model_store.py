"""
model_store.py — Save and load trained models and preprocessors.
"""

import os
import joblib
from fraud_detection_automl.config import MODEL_DIR
from fraud_detection_automl.logger import get_logger

logger = get_logger("model_store")


def save_model(obj, name: str) -> str:
    """Persist any sklearn-compatible object to MODEL_DIR/<name>.joblib."""
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    joblib.dump(obj, path)
    logger.info("Saved → %s", path)
    return path


def load_model(name: str):
    """Load a previously saved object from MODEL_DIR/<name>.joblib."""
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    obj = joblib.load(path)
    logger.info("Loaded ← %s", path)
    return obj


def list_saved_models() -> list[str]:
    """Return names (without extension) of all saved models."""
    return [
        f.replace(".joblib", "")
        for f in os.listdir(MODEL_DIR)
        if f.endswith(".joblib")
    ]
