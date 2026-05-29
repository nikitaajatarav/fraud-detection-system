"""
pipeline.py — Orchestrates the full end-to-end AutoML pipeline.

Usage:
    python -m fraud_detection_automl.pipeline
    python -m fraud_detection_automl.pipeline --samples 50000 --strategy random
"""

import argparse
import os
import numpy as np
import pandas as pd

from fraud_detection_automl.config        import DATA_DIR, RANDOM_SEED
from fraud_detection_automl.logger        import get_logger
from fraud_detection_automl.data_generator import generate_fraud_dataset
from fraud_detection_automl.preprocessor  import Preprocessor
from fraud_detection_automl.automl        import AutoMLEngine
from fraud_detection_automl.evaluator     import ModelEvaluator
from fraud_detection_automl.visualizer    import (
    plot_confusion_matrix, plot_roc_curve, plot_pr_curve,
    plot_feature_importance, plot_leaderboard, plot_score_distribution,
)
from fraud_detection_automl.model_store   import save_model
from fraud_detection_automl.reporter      import generate_report
from fraud_detection_automl.models        import get_isolation_forest

logger = get_logger("pipeline")


def run_pipeline(
    csv_path:        str | None = None,
    n_samples:       int        = 10_000,
    search_strategy: str        = "random",
) -> dict:
    """
    Execute the full pipeline.

    Parameters
    ----------
    csv_path         : path to an existing CSV; if None, synthetic data is generated
    n_samples        : number of synthetic samples (ignored if csv_path is given)
    search_strategy  : "random" | "grid"

    Returns
    -------
    dict with best_model_name, test_metrics, leaderboard, report_path
    """

    # ── 1. Data ───────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1 - Data Ingestion")
    logger.info("=" * 60)

    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        logger.info("Loaded dataset from %s  shape=%s", csv_path, df.shape)
    else:
        df = generate_fraud_dataset(n_samples=n_samples, save=True)
        logger.info("Generated synthetic dataset  shape=%s", df.shape)

    # ── 2. Preprocessing ──────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2 - Preprocessing")
    logger.info("=" * 60)

    preprocessor = Preprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.fit_transform(df)
    feature_names = preprocessor.feature_cols

    # ── 3. Anomaly baseline (Isolation Forest) ────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3 - Anomaly Detection Baseline (Isolation Forest)")
    logger.info("=" * 60)

    iso = get_isolation_forest()
    iso.fit(X_train)
    iso_preds = iso.predict(X_test)          # -1 = anomaly, 1 = normal
    iso_fraud = (iso_preds == -1).astype(int)
    from sklearn.metrics import f1_score
    iso_f1 = f1_score(y_test, iso_fraud, zero_division=0)
    logger.info("Isolation Forest F1 (unsupervised): %.4f", iso_f1)

    # ── 4. AutoML ─────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4 - AutoML (strategy=%s)", search_strategy)
    logger.info("=" * 60)

    engine = AutoMLEngine(search_strategy=search_strategy)
    results_df = engine.run(X_train, y_train, X_val, y_val)
    leaderboard = engine.get_leaderboard()

    print("\n" + "=" * 70)
    print("AutoML Leaderboard")
    print("=" * 70)
    print(leaderboard.to_string(index=False))
    print("=" * 70 + "\n")

    # ── 5. Threshold tuning ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5 - Threshold Tuning")
    logger.info("=" * 60)

    evaluator = ModelEvaluator(engine.best_model)
    optimal_threshold = evaluator.tune_threshold(X_val, y_val, metric="f1")

    # ── 6. Final evaluation ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 6 - Final Test Evaluation")
    logger.info("=" * 60)

    eval_result  = evaluator.evaluate(X_test, y_test)
    test_metrics = eval_result["metrics"]

    print("\nTest Set Metrics:")
    for k, v in test_metrics.items():
        print(f"  {k:<20} {v}")

    print("\nClassification Report:")
    print(eval_result["report"])

    # ── 7. Visualisations ─────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 7 - Visualisations")
    logger.info("=" * 60)

    plot_paths = []

    plot_paths.append(
        plot_confusion_matrix(eval_result["confusion_matrix"], engine.best_model_name)
    )
    plot_paths.append(
        plot_roc_curve(
            eval_result["roc_curve"]["fpr"],
            eval_result["roc_curve"]["tpr"],
            test_metrics["roc_auc"],
            engine.best_model_name,
        )
    )
    plot_paths.append(
        plot_pr_curve(
            eval_result["pr_curve"]["precision"],
            eval_result["pr_curve"]["recall"],
            test_metrics["avg_precision"],
            engine.best_model_name,
        )
    )
    plot_paths.append(
        plot_score_distribution(
            eval_result["y_proba"],
            eval_result["y_test"],
            engine.best_model_name,
        )
    )
    plot_paths.append(plot_leaderboard(leaderboard))

    # Feature importance (tree-based models only)
    best = engine.best_model
    if hasattr(best, "feature_importances_"):
        plot_paths.append(
            plot_feature_importance(
                best.feature_importances_,
                feature_names,
                engine.best_model_name,
            )
        )

    # ── 8. Save artefacts ─────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 8 - Saving Artefacts")
    logger.info("=" * 60)

    save_model(engine.best_model, "best_model")
    save_model(preprocessor,      "preprocessor")
    save_model(engine,            "automl_engine")

    # ── 9. Report ─────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 9 - Generating Report")
    logger.info("=" * 60)

    report_path = generate_report(
        leaderboard, engine.best_model_name, test_metrics, plot_paths
    )

    logger.info("Pipeline complete. Report -> %s", report_path)

    return {
        "best_model_name": engine.best_model_name,
        "test_metrics":    test_metrics,
        "leaderboard":     leaderboard,
        "report_path":     report_path,
    }


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud Detection AutoML Pipeline")
    parser.add_argument("--csv",      type=str,  default=None,     help="Path to CSV dataset")
    parser.add_argument("--samples",  type=int,  default=10_000,   help="Synthetic sample count")
    parser.add_argument("--strategy", type=str,  default="random", choices=["random", "grid"],
                        help="Hyperparameter search strategy")
    args = parser.parse_args()

    run_pipeline(
        csv_path=args.csv,
        n_samples=args.samples,
        search_strategy=args.strategy,
    )
