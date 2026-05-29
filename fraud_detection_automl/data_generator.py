"""
data_generator.py — Generates a synthetic fraud dataset for demonstration.

The schema mimics the popular Kaggle Credit Card Fraud dataset:
  - 28 anonymised PCA features (V1–V28)
  - Amount, Time
  - Class  (0 = legitimate, 1 = fraud)
"""

import numpy as np
import pandas as pd
import os
from fraud_detection_automl.config import DATA_DIR, RANDOM_SEED
from fraud_detection_automl.logger import get_logger

logger = get_logger("data_generator")


def generate_fraud_dataset(
    n_samples: int = 10_000,
    fraud_ratio: float = 0.02,
    save: bool = True,
) -> pd.DataFrame:
    """
    Generate a synthetic credit-card-style fraud dataset.

    Parameters
    ----------
    n_samples   : total number of transactions
    fraud_ratio : fraction of fraudulent transactions
    save        : persist to DATA_DIR/transactions.csv

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    logger.info(
        "Generating dataset — total=%d  fraud=%d  legit=%d",
        n_samples, n_fraud, n_legit,
    )

    # ── Legitimate transactions ───────────────────────────────────────────────
    legit_features = rng.normal(loc=0.0, scale=1.0, size=(n_legit, 28))
    legit_amount   = rng.exponential(scale=80, size=n_legit)
    legit_time     = np.sort(rng.uniform(0, 172_800, n_legit))  # 2-day window
    legit_labels   = np.zeros(n_legit, dtype=int)

    # ── Fraudulent transactions ───────────────────────────────────────────────
    fraud_features = rng.normal(loc=1.5, scale=2.0, size=(n_fraud, 28))
    fraud_amount   = rng.exponential(scale=300, size=n_fraud)
    fraud_time     = rng.uniform(0, 172_800, n_fraud)
    fraud_labels   = np.ones(n_fraud, dtype=int)

    # ── Combine ───────────────────────────────────────────────────────────────
    features = np.vstack([legit_features, fraud_features])
    amounts  = np.concatenate([legit_amount, fraud_amount])
    times    = np.concatenate([legit_time, fraud_time])
    labels   = np.concatenate([legit_labels, fraud_labels])

    cols = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(features, columns=cols)
    df["Amount"] = amounts
    df["Time"]   = times
    df["Class"]  = labels

    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    if save:
        path = os.path.join(DATA_DIR, "transactions.csv")
        df.to_csv(path, index=False)
        logger.info("Dataset saved → %s", path)

    return df


if __name__ == "__main__":
    df = generate_fraud_dataset(n_samples=10_000)
    print(df.head())
    print(f"\nClass distribution:\n{df['Class'].value_counts()}")
