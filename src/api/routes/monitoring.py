"""Monitoring, drift simulation, and platform settings routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from src.api.schemas import DriftSimulationRequest, SettingsUpdateRequest
from src.api.state import services

router = APIRouter(prefix="/api/v1", tags=["Monitoring & Settings"])


@router.get("/monitor/drift")
def get_drift_status() -> dict[str, Any]:
    services.startup()
    return services.monitor.get_drift_status()


@router.get("/monitor/performance")
def get_performance_status() -> dict[str, Any]:
    services.startup()
    return services.monitor.get_performance_status()


@router.post("/simulate/drift")
def simulate_drift(payload: DriftSimulationRequest) -> dict[str, Any]:
    services.startup()
    return services.monitor.run_drift_simulation(
        scenario=payload.scenario,
        magnitude=payload.magnitude,
        days=payload.days,
        adaptation_strategy=payload.adaptation_strategy,
    )


@router.get("/settings")
def get_settings() -> dict[str, Any]:
    services.startup()
    return services.db.get_settings()


@router.put("/settings")
def update_settings(payload: SettingsUpdateRequest) -> dict[str, Any]:
    services.startup()
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    saved = services.db.save_settings(updates)
    if "risk_cutoff" in updates:
        services.inference.threshold = float(updates["risk_cutoff"])
    return saved
