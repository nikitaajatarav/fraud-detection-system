"""
api.py — FastAPI REST service for real-time fraud prediction.

Run with:
    uvicorn fraud_detection_automl.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import uuid
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraud_detection_automl.model_store import load_model
from fraud_detection_automl.monitor     import log_prediction, generate_alerts
from fraud_detection_automl.config      import FRAUD_THRESHOLD
from fraud_detection_automl.logger      import get_logger

logger = get_logger("api")

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud scoring powered by AutoML",
    version="1.0.0",
)

# ── Lazy-load model and preprocessor on first request ─────────────────────────
_model       = None
_preprocessor = None


def _load_artifacts():
    global _model, _preprocessor
    if _model is None:
        _model        = load_model("best_model")
        _preprocessor = load_model("preprocessor")
        logger.info("Model and preprocessor loaded.")


# ── Request / Response schemas ────────────────────────────────────────────────

class Transaction(BaseModel):
    """Single transaction payload. Provide raw feature values."""
    features: dict[str, float] = Field(
        ...,
        example={f"V{i}": 0.0 for i in range(1, 29)} | {"Amount": 100.0, "Time": 3600.0},
    )
    transaction_id: str | None = None
    threshold: float = FRAUD_THRESHOLD


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_score:    float
    prediction:     int          # 0 = legitimate, 1 = fraud
    alert:          bool
    threshold:      float


class BatchRequest(BaseModel):
    transactions: list[Transaction]


class BatchResponse(BaseModel):
    results: list[PredictionResponse]
    total:   int
    flagged: int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: Transaction):
    """Score a single transaction."""
    _load_artifacts()

    tx_id = tx.transaction_id or str(uuid.uuid4())
    df    = pd.DataFrame([tx.features])

    try:
        X     = _preprocessor.transform(df)
        score = float(_model.predict_proba(X)[0, 1])
        pred  = int(score >= tx.threshold)
    except Exception as exc:
        logger.error("Prediction error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    log_prediction(tx_id, score, pred, tx.threshold)

    return PredictionResponse(
        transaction_id=tx_id,
        fraud_score=round(score, 6),
        prediction=pred,
        alert=bool(score >= tx.threshold),
        threshold=tx.threshold,
    )


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    """Score a batch of transactions."""
    _load_artifacts()

    results = []
    for tx in req.transactions:
        tx_id = tx.transaction_id or str(uuid.uuid4())
        df    = pd.DataFrame([tx.features])
        try:
            X     = _preprocessor.transform(df)
            score = float(_model.predict_proba(X)[0, 1])
            pred  = int(score >= tx.threshold)
        except Exception as exc:
            logger.error("Batch prediction error for %s: %s", tx_id, exc)
            score, pred = 0.0, 0

        log_prediction(tx_id, score, pred, tx.threshold)
        results.append(
            PredictionResponse(
                transaction_id=tx_id,
                fraud_score=round(score, 6),
                prediction=pred,
                alert=bool(score >= tx.threshold),
                threshold=tx.threshold,
            )
        )

    flagged = sum(r.alert for r in results)
    return BatchResponse(results=results, total=len(results), flagged=flagged)


@app.get("/models")
def list_models():
    """List all saved models."""
    from fraud_detection_automl.model_store import list_saved_models
    return {"models": list_saved_models()}
