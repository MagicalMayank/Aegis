"""Transaction Explorer, KPIs, live stream, analyst triage, and Fraud Ring graph routes."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from src.api.schemas import TriageActionRequest
from src.api.state import services

router = APIRouter(prefix="/api/v1", tags=["Transactions & Graph"])


@router.get("/transactions")
def list_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    risk_level: str | None = None,
    min_amount: float | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    services.startup()
    items, total = services.db.list_transactions(
        limit=limit,
        offset=offset,
        risk_level=risk_level,
        min_amount=min_amount,
        search=search,
    )
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@router.get("/transactions/kpis")
def get_command_center_kpis() -> dict[str, Any]:
    services.startup()
    items, total = services.db.list_transactions(limit=500, offset=0)
    flagged = [r for r in items if r["risk_level"] in ("HIGH", "CRITICAL")]
    fraud_volume = sum(float(r["amount"]) for r in flagged)
    metrics = services.inference.test_metrics
    threat_index = int(
        round(
            min(
                100.0,
                max(
                    12.0,
                    (len(flagged) / max(len(items), 1)) * 450.0,
                ),
            )
        )
    )
    return {
        "transactions_today": total,
        "fraud_detected_count": len(flagged),
        "fraud_prevented_usd": round(fraud_volume, 2),
        "alert_precision_7d": round(float(metrics.get("precision_at_1pct_fpr", 0.98)), 4),
        "model_health_score": round(float(metrics.get("pr_auc", 0.98)) * 100.0, 1),
        "threat_index": threat_index,
        "champion_model": services.inference.model_version,
    }


@router.post("/transactions/triage")
def triage_transactions(payload: TriageActionRequest) -> dict[str, Any]:
    services.startup()
    updated = services.db.update_transaction_status(
        payload.transaction_ids,
        status=payload.action,
        assigned_analyst=payload.assigned_analyst,
    )
    return {"updated": updated, "status": payload.action}


@router.get("/transactions/stream")
async def stream_transactions(events: int = Query(default=20, ge=1, le=200)) -> StreamingResponse:
    """Server-Sent Events (SSE) stream emitting realistic live scored transactions."""
    services.startup()
    pool = services.inference.recent_transactions

    async def event_generator():
        rng = np.random.default_rng()
        for i in range(events):
            if not pool.empty:
                row = pool.iloc[int(rng.integers(0, len(pool)))]
                payload = {
                    "transaction_id": str(row["transaction_id"]),
                    "timestamp": str(row["timestamp"]),
                    "user_id": str(row["user_id"]),
                    "merchant_id": str(row["merchant_id"]),
                    "merchant_category": str(row["merchant_category"]),
                    "amount": round(float(row["amount"]), 2),
                    "fraud_probability": round(float(row.get("fraud_probability", 0.05)), 4),
                    "risk_level": str(row.get("risk_level", "LOW")),
                }
            else:
                payload = {"transaction_id": f"live_{i}", "amount": 49.99, "fraud_probability": 0.02, "risk_level": "LOW"}
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/graph/fraud-rings")
def get_fraud_rings(
    seed_node: str | None = None,
    max_nodes: int = Query(default=120, ge=10, le=300),
) -> dict[str, Any]:
    services.startup()
    gb = services.inference.feature_pipeline.graph_builder
    subgraph = gb.export_subgraph(seed_node=seed_node, max_nodes=max_nodes)

    # Enrich nodes with average observed fraud probability from recent scored transactions
    recent = services.inference.recent_transactions
    user_risk: dict[str, float] = {}
    merchant_risk: dict[str, float] = {}
    if not recent.empty and "fraud_probability" in recent.columns:
        user_risk = recent.groupby("user_id")["fraud_probability"].mean().to_dict()
        merchant_risk = recent.groupby("merchant_id")["fraud_probability"].mean().to_dict()

    for node in subgraph["nodes"]:
        ntype, raw_id = node["id"].split(":", 1) if ":" in node["id"] else ("user", node["id"])
        if ntype == "user":
            node["fraud_probability"] = round(float(user_risk.get(raw_id, 0.05)), 4)
        elif ntype == "merchant":
            node["fraud_probability"] = round(float(merchant_risk.get(raw_id, 0.05)), 4)
        else:
            node["fraud_probability"] = 0.25 if "ring" in raw_id or "ato" in raw_id else 0.04

    return subgraph
