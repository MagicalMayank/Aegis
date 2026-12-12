"""Stacking and blending ensembles combining supervised GBDTs + anomaly detectors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.models.anomaly import AutoencoderModel, IsolationForestModel
from src.models.base import BaseFraudModel
from src.models.ensemble import XGBoostModel


class StackingFraudEnsemble(BaseFraudModel):
    """Two-level stack: Level-0 (XGBoost + IsoForest + Autoencoder) -> Level-1 LogReg."""

    name = "stacking_ensemble"
    tier = "ensemble"

    def __init__(
        self,
        level0_models: list[BaseFraudModel] | None = None,
        meta_C: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.meta_C = meta_C
        self.level0_models: list[BaseFraudModel] = level0_models or [
            XGBoostModel(seed=seed),
            IsolationForestModel(seed=seed),
            AutoencoderModel(seed=seed),
        ]
        self.meta_learner = LogisticRegression(C=meta_C, class_weight="balanced", random_state=seed)

    def _level0_matrix(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        preds = [m.predict_proba(X) for m in self.level0_models]
        return np.column_stack(preds)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> StackingFraudEnsemble:
        # Train Level-0 models on training partition; fit Level-1 meta-learner on held-out
        # temporal validation partition when available to prevent overfitting to XGBoost train fit.
        for model in self.level0_models:
            model.fit(X, y, X_val=X_val, y_val=y_val)

        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            meta_X = self._level0_matrix(X_val)
            meta_y = np.asarray(y_val, dtype=int)
        else:
            meta_X = self._level0_matrix(X)
            meta_y = np.asarray(y, dtype=int)

        self.meta_learner.fit(meta_X, meta_y)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        meta_X = self._level0_matrix(X)
        return self.meta_learner.predict_proba(meta_X)[:, 1]

    def get_params(self) -> dict[str, Any]:
        return {
            "level0": [m.name for m in self.level0_models],
            "meta_C": self.meta_C,
            "meta_weights": [round(float(w), 4) for w in self.meta_learner.coef_[0]]
            if hasattr(self.meta_learner, "coef_")
            else [],
        }


class BlendingFraudEnsemble(BaseFraudModel):
    """Weighted blend over Level-0 models (default: 0.5 XGB + 0.3 IsoForest + 0.2 AE)."""

    name = "blending_ensemble"
    tier = "ensemble"

    def __init__(
        self,
        models: list[BaseFraudModel] | None = None,
        weights: tuple[float, ...] = (0.5, 0.3, 0.2),
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.models: list[BaseFraudModel] = models or [
            XGBoostModel(seed=seed),
            IsolationForestModel(seed=seed),
            AutoencoderModel(seed=seed),
        ]
        total_w = float(sum(weights))
        self.weights = tuple(float(w) / total_w for w in weights)
        if len(self.models) != len(self.weights):
            raise ValueError("Number of models and blending weights must match")

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> BlendingFraudEnsemble:
        for model in self.models:
            model.fit(X, y, X_val=X_val, y_val=y_val)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        blended = np.zeros(len(X), dtype=np.float64)
        for model, w in zip(self.models, self.weights, strict=True):
            blended += w * model.predict_proba(X)
        return np.clip(blended, 0.0, 1.0)

    def get_params(self) -> dict[str, Any]:
        return {
            "models": [m.name for m in self.models],
            "weights": list(self.weights),
        }
