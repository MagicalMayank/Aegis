"""Tier 2 tree ensemble models: Random Forest, XGBoost, LightGBM, CatBoost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from src.models.base import BaseFraudModel


def _to_clean_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class RandomForestModel(BaseFraudModel):
    """Balanced Random Forest classifier."""

    name = "random_forest"
    tier = "tier2_ensemble"

    def __init__(
        self,
        n_estimators: int = 250,
        max_depth: int = 14,
        min_samples_leaf: int = 20,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> RandomForestModel:
        self.model.fit(_to_clean_array(X), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("CatBoostModel must be fitted before predict_proba")
        return self.model.predict_proba(_to_clean_array(X))[:, 1]

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
        }


class XGBoostModel(BaseFraudModel):
    """Histogram XGBoost classifier with imbalance scaling and optional early stopping."""

    name = "xgboost"
    tier = "tier2_ensemble"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        early_stopping_rounds: int = 40,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.model: xgb.XGBClassifier | None = None

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> XGBoostModel:
        y_arr = np.asarray(y, dtype=int)
        pos = max(int(np.sum(y_arr == 1)), 1)
        neg = max(int(np.sum(y_arr == 0)), 1)
        spw = min(float(neg / pos), 25.0)

        use_es = X_val is not None and y_val is not None and len(np.unique(y_val)) > 1
        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=spw,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=self.early_stopping_rounds if use_es else None,
            n_jobs=-1,
            random_state=self.seed,
        )

        X_tr = _to_clean_array(X)
        if use_es and X_val is not None and y_val is not None:
            self.model.fit(
                X_tr,
                y_arr,
                eval_set=[(_to_clean_array(X_val), np.asarray(y_val, dtype=int))],
                verbose=False,
            )
        else:
            self.model.fit(X_tr, y_arr, verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoostModel must be fitted before predict_proba")
        arr = _to_clean_array(X)
        if len(arr) < 512:
            self.model.set_params(n_jobs=1)
        return self.model.predict_proba(arr)[:, 1]

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
        }


class LightGBMModel(BaseFraudModel):
    """LightGBM classifier benchmarked for low-latency tabular inference."""

    name = "lightgbm"
    tier = "tier2_ensemble"

    def __init__(
        self,
        n_estimators: int = 500,
        num_leaves: int = 63,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.seed = seed
        self.model: Any = None

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> LightGBMModel:
        import lightgbm as lgb

        y_arr = np.asarray(y, dtype=int)
        pos = max(int(np.sum(y_arr == 1)), 1)
        neg = max(int(np.sum(y_arr == 0)), 1)
        spw = min(float(neg / pos), 25.0)

        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=spw,
            n_jobs=-1,
            random_state=self.seed,
            verbose=-1,
        )
        X_tr = _to_clean_array(X)
        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            self.model.fit(
                X_tr,
                y_arr,
                eval_set=[(_to_clean_array(X_val), np.asarray(y_val, dtype=int))],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
        else:
            self.model.fit(X_tr, y_arr)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBMModel must be fitted before predict_proba")
        return self.model.predict_proba(_to_clean_array(X))[:, 1]

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
        }


class CatBoostModel(BaseFraudModel):
    """CatBoost gradient boosting classifier."""

    name = "catboost"
    tier = "tier2_ensemble"

    def __init__(
        self,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.seed = seed
        self.model: Any = None

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> CatBoostModel:
        from catboost import CatBoostClassifier

        self.model = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            auto_class_weights="Balanced",
            eval_metric="PRAUC",
            random_seed=self.seed,
            verbose=0,
        )
        X_tr = _to_clean_array(X)
        y_arr = np.asarray(y, dtype=int)
        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            self.model.fit(
                X_tr,
                y_arr,
                eval_set=(_to_clean_array(X_val), np.asarray(y_val, dtype=int)),
                early_stopping_rounds=40,
                verbose=False,
            )
        else:
            self.model.fit(X_tr, y_arr, verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("CatBoostModel must be fitted before predict_proba")
        return self.model.predict_proba(_to_clean_array(X))[:, 1]

    def get_params(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
        }
