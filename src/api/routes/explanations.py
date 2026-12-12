"""Explainability routes: per-transaction SHAP + NL + DiCE & What-If Simulator."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from src.api.schemas import TransactionInput
from src.api.state import services
from src.pipeline.inference import TransactionNotFoundError

router = APIRouter(prefix="/api/v1", tags=["Explainability"])


@router.post("/explain/what-if")
def explain_what_if(
    payload: TransactionInput,
    include_counterfactuals: bool = Query(default=True),
) -> dict[str, Any]:
    services.startup()
    return services.inference.explain_what_if(
        payload.model_dump(),
        include_counterfactuals=include_counterfactuals,
    )


@router.get("/explain/{transaction_id}")
def explain_transaction(
    transaction_id: str,
    include_counterfactuals: bool = Query(default=False),
) -> dict[str, Any]:
    services.startup()
    fallback = services.db.get_transaction(transaction_id)
    try:
        return services.inference.explain_by_transaction_id(
            transaction_id,
            include_counterfactuals=include_counterfactuals,
            fallback_record=fallback,
        )
    except TransactionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
