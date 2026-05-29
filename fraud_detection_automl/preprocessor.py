"""
preprocessor.py — Data cleaning, feature engineering, scaling, and SMOTE.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

from fraud_detection_automl.config import (
    TARGET_COLUMN, TEST_SIZE, VAL_SIZE,
    SCALER, HANDLE_IMBALANCE, PCA_COMPONENTS, RANDOM_SEED,
)
from fraud_detection_automl.logger import get_logger

logger = get_logger("preprocessor")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values: median for numeric, mode for categorical."""
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype in [np.float64, np.int64, float, int]:
                df[col].fillna(df[col].median(), inplace=True)
                logger.debug("Imputed numeric column '%s' with median.", col)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
                logger.debug("Imputed categorical column '%s' with mode.", col)
    return df


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode low-cardinality and one-hot-encode high-cardinality columns."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        n_unique = df[col].nunique()
        if n_unique <= 10:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            logger.debug("Label-encoded '%s' (%d unique).", col, n_unique)
        else:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
            logger.debug("One-hot-encoded '%s' (%d unique).", col, n_unique)
    return df


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features."""
    if "Amount" in df.columns:
        df["Amount_log"]  = np.log1p(df["Amount"])
        df["Amount_sqrt"] = np.sqrt(df["Amount"])
    if "Time" in df.columns:
        df["Hour"] = (df["Time"] // 3600) % 24   # hour of day
    return df


# ── Main preprocessing pipeline ───────────────────────────────────────────────

class Preprocessor:
    """
    Stateful preprocessor that fits on training data and transforms all splits.
    """

    def __init__(self):
        self.scaler     = None
        self.pca        = None
        self.feature_cols: list[str] = []

    # ── fit_transform ─────────────────────────────────────────────────────────
    def fit_transform(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: clean → engineer → split → scale → (SMOTE) → (PCA).

        Returns
        -------
        X_train, X_val, X_test, y_train, y_val, y_test
        """
        logger.info("Starting preprocessing pipeline …")

        df = df.copy()
        df = _impute_missing(df)
        df = _encode_categoricals(df)
        df = _add_features(df)

        # Separate target
        y = df[TARGET_COLUMN].values
        X = df.drop(columns=[TARGET_COLUMN])
        self.feature_cols = X.columns.tolist()

        # Train / test split
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
        )

        # Train / val split
        val_frac = VAL_SIZE / (1 - TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full,
            test_size=val_frac, random_state=RANDOM_SEED, stratify=y_train_full,
        )

        logger.info(
            "Split sizes — train=%d  val=%d  test=%d",
            len(X_train), len(X_val), len(X_test),
        )

        # Scaling
        if SCALER == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()

        X_train = self.scaler.fit_transform(X_train)
        X_val   = self.scaler.transform(X_val)
        X_test  = self.scaler.transform(X_test)
        logger.info("Scaling applied: %s", SCALER)

        # SMOTE
        if HANDLE_IMBALANCE:
            smote = SMOTE(random_state=RANDOM_SEED)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            logger.info(
                "SMOTE applied — resampled train size=%d  fraud=%d",
                len(y_train), int(y_train.sum()),
            )

        # PCA
        if PCA_COMPONENTS:
            self.pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_SEED)
            X_train = self.pca.fit_transform(X_train)
            X_val   = self.pca.transform(X_val)
            X_test  = self.pca.transform(X_test)
            logger.info("PCA applied — components=%d", PCA_COMPONENTS)

        logger.info("Preprocessing complete.")
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ── transform (inference) ─────────────────────────────────────────────────
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using the fitted scaler (and PCA if enabled)."""
        df = df.copy()
        df = _impute_missing(df)
        df = _encode_categoricals(df)
        df = _add_features(df)

        # Align columns
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_cols]

        X = self.scaler.transform(df)
        if self.pca:
            X = self.pca.transform(X)
        return X
