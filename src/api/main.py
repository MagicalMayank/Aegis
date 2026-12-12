"""AEGIS FastAPI application entrypoint."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import explanations, monitoring, predictions, transactions
from src.api.state import services


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Bind port immediately on cloud hosts; warm inference lazily or via startup flag
    if os.environ.get("AEGIS_EAGER_STARTUP", "true").lower() == "true":
        services.startup()
    yield


app = FastAPI(
    title="AEGIS Fraud Detection Platform API",
    version="1.0.0",
    description="Real-time fraud scoring, concept drift monitoring, graph intelligence, and XAI.",
    lifespan=lifespan,
)

origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predictions.router)
app.include_router(transactions.router)
app.include_router(explanations.router)
app.include_router(monitoring.router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    if not services._initialized:
        return {"status": "ok", "model_version": "warming", "redis_connected": "false"}
    return {
        "status": "ok",
        "model_version": services.inference.model_version,
        "redis_connected": str(services.inference.feature_store.is_redis_connected).lower(),
    }
