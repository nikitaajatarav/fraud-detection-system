"""
feature_selector.py — Automated feature selection utilities.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, mutual_info_classif

from fraud_detection_automl.config import RANDOM_SEED
from fraud_detection_automl.logger import get_logger

logger = get_logger("feature_selector")


def correlation_filter(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.95,
) -> list[str]:
    """
    Remove features that are highly correlated with each other (|r| > threshold).
    Returns the list of kept column names.
    """
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    kept = [c for c in X.columns if c not in to_drop]
    logger.info(
        "Correlation filter: dropped %d features, kept %d.",
        len(to_drop), len(kept),
    )
    return kept


def importance_filter(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    top_k: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Select features by Random Forest importance.

    Parameters
    ----------
    X            : scaled feature matrix
    y            : target array
    feature_names: column names matching X
    top_k        : keep top-k features; None = keep all above mean importance

    Returns
    -------
    X_selected, selected_feature_names
    """
    rf = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1
    )
    rf.fit(X, y)
    importances = rf.feature_importances_

    if top_k:
        indices = np.argsort(importances)[::-1][:top_k]
    else:
        threshold = importances.mean()
        indices = np.where(importances >= threshold)[0]

    selected_names = [feature_names[i] for i in indices]
    logger.info(
        "Importance filter: selected %d / %d features.",
        len(selected_names), len(feature_names),
    )
    return X[:, indices], selected_names


def mutual_info_filter(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    top_k: int = 20,
) -> tuple[np.ndarray, list[str]]:
    """Select top-k features by mutual information with the target."""
    mi = mutual_info_classif(X, y, random_state=RANDOM_SEED)
    indices = np.argsort(mi)[::-1][:top_k]
    selected_names = [feature_names[i] for i in indices]
    logger.info(
        "Mutual-info filter: selected %d / %d features.",
        len(selected_names), len(feature_names),
    )
    return X[:, indices], selected_names
