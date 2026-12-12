"""Celery background tasks for retraining, scheduled drift checks, and alert batching."""

from __future__ import annotations

import os
from typing import Any

from celery import Celery

BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/1")
RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/2")

celery_app = Celery("aegis", broker=BROKER_URL, backend=RESULT_BACKEND)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_always_eager=os.environ.get("CELERY_EAGER", "true").lower() == "true",
)


@celery_app.task(name="aegis.run_drift_check")
def run_drift_check_task() -> dict[str, Any]:
    """Periodic drift check evaluating PSI and rolling PR-AUC."""
    from src.pipeline.inference import InferenceService
    from src.pipeline.monitor import MonitoringService

    inf = InferenceService()
    mon = MonitoringService(inf)
    return mon.get_drift_status()


@celery_app.task(name="aegis.retrain_champion")
def retrain_champion_task(fast_mode: bool = True) -> dict[str, Any]:
    """Retrain Tier 2/ensemble candidates on materialized FeatureStore tables."""
    from src.pipeline.train import load_offline_splits_from_store, train_and_evaluate_suite

    tr, va, te = load_offline_splits_from_store()
    results_df, champion = train_and_evaluate_suite(
        tr, va, te, model_names=["xgboost", "lightgbm", "isolation_forest", "blending_ensemble"], fast_mode=fast_mode
    )
    return {
        "champion": champion.model_name,
        "threshold": champion.threshold,
        "test_metrics": champion.test_metrics,
        "candidates": len(results_df),
    }


@celery_app.task(name="aegis.run_drift_simulation")
def run_drift_simulation_task(
    scenario: str = "sudden",
    magnitude: float = 0.6,
    days: int = 45,
) -> dict[str, Any]:
    """Execute ConceptDriftSimulator asynchronously."""
    from src.pipeline.inference import InferenceService
    from src.pipeline.monitor import MonitoringService

    mon = MonitoringService(InferenceService())
    return mon.run_drift_simulation(scenario=scenario, magnitude=magnitude, days=days)
