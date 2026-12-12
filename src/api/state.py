"""Shared runtime container initializing InferenceService, MonitoringService, and DB."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.api.db import AegisDatabase
from src.pipeline.inference import InferenceService
from src.pipeline.monitor import MonitoringService


@dataclass
class AegisServices:
    inference: InferenceService = field(default_factory=InferenceService)
    db: AegisDatabase = field(default_factory=AegisDatabase)
    monitor: MonitoringService = field(init=False)
    _initialized: bool = False

    def __post_init__(self) -> None:
        self.monitor = MonitoringService(self.inference)

    def startup(self) -> None:
        if self._initialized:
            return
        self.inference.load()
        if not self.inference.recent_transactions.empty:
            sample = self.inference.recent_transactions.tail(500).copy()
            records = sample.to_dict(orient="records")
            self.db.seed_transactions_if_empty(records)
        self._initialized = True


services = AegisServices()
