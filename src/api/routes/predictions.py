"""Prediction routes: single real-time scoring and up-to-10K batch scoring."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter

from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictionResponse,
    TransactionInput,
)
from src.api.state import services

router = APIRouter(prefix="/api/v1", tags=["Predictions"])


@router.post("/predict", response_model=PredictionResponse)
def predict_single(payload: TransactionInput) -> PredictionResponse:
    services.startup()
    data = payload.model_dump()
    result = services.inference.predict_one(
        data,
        include_explanation=payload.include_explanation,
    )
    services.db.upsert_transaction(
        {
            "transaction_id": result["transaction_id"],
            "timestamp": data.get("timestamp") or datetime.now(timezone.utc).isoformat(),
            "user_id": data["user_id"],
            "merchant_id": data["merchant_id"],
            "merchant_category": data["merchant_category"],
            "amount": data["amount"],
            "fraud_probability": result["fraud_probability"],
            "risk_level": result["risk_level"],
            "status": "FLAGGED" if result["flagged"] else "CLEARED",
            "explanation": result["explanation"],
        }
    )
    return PredictionResponse(**result)


@router.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    services.startup()
    items = [t.model_dump() for t in payload.transactions]
    res = services.inference.predict_batch(items)
    return BatchPredictResponse(**res)
