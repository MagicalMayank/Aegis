"""Base protocol and serialization helpers for all AEGIS fraud models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class BaseFraudModel(ABC):
    """Unified interface for Tier 1-3, anomaly, and ensemble fraud detectors."""

    name: str = "base_model"
    tier: str = "unknown"

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> BaseFraudModel:
        """Fit model on training features and binary fraud labels."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return 1D array of fraud probabilities/scores in [0.0, 1.0]."""

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions given a decision threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def get_params(self) -> dict[str, Any]:
        """Return serializable hyperparameters for MLflow tracking."""
        return {}

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> BaseFraudModel:
        return joblib.load(path)
