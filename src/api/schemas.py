"""Pydantic v2 request and response schemas for the AEGIS FastAPI service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    transaction_id: str | None = None
    timestamp: str | None = None
    user_id: str = Field(..., min_length=1)
    card_id: str | None = None
    merchant_id: str = Field(..., min_length=1)
    merchant_category: str = "ecommerce_retail"
    device_id: str | None = None
    ip_address: str = "192.168.1.1"
    email_domain: str = "gmail.com"
    amount: float = Field(..., ge=0.0)
    latitude: float = Field(default=40.7128, ge=-90.0, le=90.0)
    longitude: float = Field(default=-74.0060, ge=-180.0, le=180.0)
    payment_method: str = "card_online"
    is_card_present: int = Field(default=0, ge=0, le=1)
    include_explanation: bool = True


class BatchPredictRequest(BaseModel):
    transactions: list[TransactionInput] = Field(..., max_length=10000)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    risk_level: str
    flagged: bool
    threshold: float
    explanation: str
    top_features: list[dict[str, Any]] = []
    model_version: str
    latency_ms: float


class BatchPredictResponse(BaseModel):
    count: int
    predictions: list[dict[str, Any]]
    latency_ms: float


class TriageActionRequest(BaseModel):
    transaction_ids: list[str] = Field(..., min_length=1)
    action: str = Field(..., pattern="^(APPROVED|REJECTED|INVESTIGATING|ASSIGNED)$")
    assigned_analyst: str | None = None


class DriftSimulationRequest(BaseModel):
    scenario: str = Field(default="sudden", pattern="^(sudden|gradual|adversarial|seasonal)$")
    magnitude: float = Field(default=0.6, ge=0.0, le=1.0)
    days: int = Field(default=45, ge=14, le=180)
    adaptation_strategy: str = "triggered_retrain"


class SettingsUpdateRequest(BaseModel):
    risk_cutoff: float | None = Field(default=None, ge=0.01, le=0.99)
    tp_benefit: float | None = Field(default=None, ge=0.0)
    fp_cost: float | None = Field(default=None, ge=0.0)
    fn_cost: float | None = Field(default=None, ge=0.0)
    slack_webhook_url: str | None = None
    email_webhook: str | None = None
    alert_batch_minutes: int | None = Field(default=None, ge=1, le=60)
    champion_version: str | None = None
    ab_challenger_pct: int | None = Field(default=None, ge=0, le=50)
    retraining_schedule: str | None = None
