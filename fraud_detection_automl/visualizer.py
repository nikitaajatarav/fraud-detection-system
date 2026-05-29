"""
visualizer.py — All plots: confusion matrix, ROC, PR curve, feature importance.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import seaborn as sns

from fraud_detection_automl.config import REPORT_DIR
from fraud_detection_automl.logger import get_logger

logger = get_logger("visualizer")

sns.set_theme(style="whitegrid", palette="muted")


def _save(fig: plt.Figure, filename: str) -> str:
    path = os.path.join(REPORT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Plot saved → %s", path)
    return path


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, model_name: str = "") -> str:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    return _save(fig, f"confusion_matrix_{model_name.replace(' ', '_')}.png")


# ── ROC Curve ─────────────────────────────────────────────────────────────────

def plot_roc_curve(fpr, tpr, roc_auc: float, model_name: str = "") -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(loc="lower right")
    return _save(fig, f"roc_curve_{model_name.replace(' ', '_')}.png")


# ── Precision-Recall Curve ────────────────────────────────────────────────────

def plot_pr_curve(precision, recall, avg_prec: float, model_name: str = "") -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, lw=2, label=f"AP = {avg_prec:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {model_name}")
    ax.legend(loc="upper right")
    return _save(fig, f"pr_curve_{model_name.replace(' ', '_')}.png")


# ── Feature Importance ────────────────────────────────────────────────────────

def plot_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    model_name: str = "",
    top_n: int = 20,
) -> str:
    indices = np.argsort(importances)[::-1][:top_n]
    top_names  = [feature_names[i] for i in indices]
    top_values = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=top_values, y=top_names, ax=ax, palette="viridis")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top-{top_n} Feature Importances — {model_name}")
    return _save(fig, f"feature_importance_{model_name.replace(' ', '_')}.png")


# ── AutoML Leaderboard ────────────────────────────────────────────────────────

def plot_leaderboard(leaderboard: pd.DataFrame) -> str:
    metrics = ["val_f1", "val_roc_auc", "val_precision", "val_recall"]
    metrics = [m for m in metrics if m in leaderboard.columns]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(leaderboard))
    width = 0.2

    for i, metric in enumerate(metrics):
        ax.bar(
            x + i * width,
            leaderboard[metric],
            width,
            label=metric.replace("val_", ""),
        )

    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(leaderboard["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("AutoML Leaderboard")
    ax.legend()
    return _save(fig, "automl_leaderboard.png")


# ── Fraud Score Distribution ──────────────────────────────────────────────────

def plot_score_distribution(
    y_proba: np.ndarray,
    y_true:  np.ndarray,
    model_name: str = "",
) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, name, color in [(0, "Legitimate", "steelblue"), (1, "Fraud", "tomato")]:
        ax.hist(
            y_proba[y_true == label],
            bins=50, alpha=0.6, label=name, color=color, density=True,
        )
    ax.set_xlabel("Fraud Probability Score")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution — {model_name}")
    ax.legend()
    return _save(fig, f"score_distribution_{model_name.replace(' ', '_')}.png")
