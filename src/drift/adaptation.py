"""Concept drift adaptation strategies benchmarked in AEGIS."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from river.forest import ARFClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseFraudModel
from src.models.ensemble import XGBoostModel
from src.pipeline.evaluate import CostMatrix, optimize_threshold


def _clean_X(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    arr = df[feature_cols].to_numpy(dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class AdaptationStepResult:
    """Telemetry recorded per simulated day for an adaptation strategy."""

    retrained: bool = False
    threshold: float = 0.5
    note: str = ""


class BaseDriftAdapter(ABC):
    """Unified interface for static, periodic, triggered, online, and expert-ensemble adapters."""

    name: str = "base_adapter"

    @abstractmethod
    def initialize(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        initial_model: BaseFraudModel | None = None,
    ) -> None:
        """Fit or warm-start the adapter on initial pre-drift reference data."""

    @abstractmethod
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Score incoming transactions in [0, 1]."""

    @abstractmethod
    def adapt(
        self,
        day_idx: int,
        recent_history_df: pd.DataFrame,
        drift_detected: bool,
    ) -> AdaptationStepResult:
        """Optionally update model weights or thresholds after a day's observations."""


class StaticBaselineAdapter(BaseDriftAdapter):
    """Control strategy: frozen model with zero adaptation."""

    name = "static_baseline"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.feature_cols: list[str] = []
        self.model: BaseFraudModel | None = None
        self.threshold: float = 0.5

    def initialize(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        initial_model: BaseFraudModel | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.model = initial_model or XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed)
        if initial_model is None:
            self.model.fit(train_df[feature_cols], train_df["is_fraud"].to_numpy(dtype=int))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(df[self.feature_cols])

    def adapt(
        self,
        day_idx: int,
        recent_history_df: pd.DataFrame,
        drift_detected: bool,
    ) -> AdaptationStepResult:
        return AdaptationStepResult(retrained=False, threshold=self.threshold)


class PeriodicRetrainAdapter(BaseDriftAdapter):
    """Retrains on a trailing rolling window on a fixed calendar interval."""

    name = "periodic_retrain"

    def __init__(
        self,
        interval_days: int = 7,
        rolling_window_days: int = 45,
        seed: int = 42,
    ) -> None:
        self.interval_days = interval_days
        self.rolling_window_days = rolling_window_days
        self.seed = seed
        self.feature_cols: list[str] = []
        self.model: BaseFraudModel | None = None
        self.threshold: float = 0.5
        self._last_retrain_day: int = 0

    def initialize(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        initial_model: BaseFraudModel | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.model = initial_model or XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed)
        if initial_model is None:
            self.model.fit(train_df[feature_cols], train_df["is_fraud"].to_numpy(dtype=int))
        self._last_retrain_day = 0

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(df[self.feature_cols])

    def adapt(
        self,
        day_idx: int,
        recent_history_df: pd.DataFrame,
        drift_detected: bool,
    ) -> AdaptationStepResult:
        if (day_idx - self._last_retrain_day) >= self.interval_days and recent_history_df["is_fraud"].nunique() > 1:
            fresh = XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed + day_idx)
            fresh.fit(recent_history_df[self.feature_cols], recent_history_df["is_fraud"].to_numpy(dtype=int))
            self.model = fresh
            self._last_retrain_day = day_idx
            return AdaptationStepResult(retrained=True, threshold=self.threshold, note=f"periodic_day_{day_idx}")
        return AdaptationStepResult(retrained=False, threshold=self.threshold)


class TriggeredRetrainAdapter(BaseDriftAdapter):
    """Retrains immediately on recent rolling window when drift detector triggers."""

    name = "triggered_retrain"

    def __init__(self, cooldown_days: int = 3, seed: int = 42) -> None:
        self.cooldown_days = cooldown_days
        self.seed = seed
        self.feature_cols: list[str] = []
        self.model: BaseFraudModel | None = None
        self.threshold: float = 0.5
        self._last_retrain_day: int = -100

    def initialize(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        initial_model: BaseFraudModel | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.model = initial_model or XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed)
        if initial_model is None:
            self.model.fit(train_df[feature_cols], train_df["is_fraud"].to_numpy(dtype=int))
        self._last_retrain_day = 0

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(df[self.feature_cols])

    def adapt(
        self,
        day_idx: int,
        recent_history_df: pd.DataFrame,
        drift_detected: bool,
    ) -> AdaptationStepResult:
        can_retrain = (day_idx - self._last_retrain_day) >= self.cooldown_days
        if drift_detected and can_retrain and recent_history_df["is_fraud"].nunique() > 1:
            # Weight recent post-drift observations higher so new patterns dominate rapidly
            n = len(recent_history_df)
            fresh = XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed + day_idx)
            # Duplicate most recent 25% of rows to emphasize emergent drift regime
            tail_n = max(1, n // 4)
            weighted_df = pd.concat([recent_history_df, recent_history_df.iloc[-tail_n:]], ignore_index=True)
            fresh.fit(weighted_df[self.feature_cols], weighted_df["is_fraud"].to_numpy(dtype=int))
            self.model = fresh
            self._last_retrain_day = day_idx
            return AdaptationStepResult(retrained=True, threshold=self.threshold, note=f"drift_triggered_{day_idx}")
        return AdaptationStepResult(retrained=False, threshold=self.threshold)


class OnlineRiverAdapter(BaseDriftAdapter):
    """Online incremental learning via River Adaptive Random Forest (ARFClassifier)."""

    name = "online_learning_river"

    def __init__(self, n_models: int = 8, seed: int = 42, max_warmup_rows: int = 4000) -> None:
        self.n_models = n_models
        self.seed = seed
        self.max_warmup_rows = max_warmup_rows
        self.feature_cols: list[str] = []
        self.model = ARFClassifier(n_models=n_models, grace_period=100, seed=seed)

    def _iter_dicts(self, df: pd.DataFrame) -> list[dict[str, float]]:
        arr = _clean_X(df, self.feature_cols)
        cols = self.feature_cols
        return [dict(zip(cols, row.tolist(), strict=True)) for row in arr]

    def initialize(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        initial_model: BaseFraudModel | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.model = ARFClassifier(n_models=self.n_models, grace_period=100, seed=self.seed)
        warm_df = train_df.tail(self.max_warmup_rows)
        y_arr = warm_df["is_fraud"].to_numpy(dtype=int)
        for x_dict, y_val in zip(self._iter_dicts(warm_df), y_arr, strict=True):
            self.model.learn_one(x_dict, int(y_val))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = np.empty(len(df), dtype=np.float64)
        for i, x_dict in enumerate(self._iter_dicts(df)):
            p = self.model.predict_proba_one(x_dict)
            probs[i] = float(p.get(1, p.get(True, 0.0)))
        return np.clip(probs, 0.0, 1.0)

    def adapt(
        self,
        day_idx: int,
        recent_history_df: pd.DataFrame,
        drift_detected: bool,
    ) -> AdaptationStepResult:
        # Learn incrementally from the latest day's slice
        latest = recent_history_df.tail(600)
        y_arr = latest["is_fraud"].to_numpy(dtype=int)
        for x_dict, y_val in zip(self._iter_dicts(latest), y_arr, strict=True):
            self.model.learn_one(x_dict, int(y_val))
        return AdaptationStepResult(retrained=True, threshold=0.5, note="online_incremental")


@dataclass
class _ExpertEntry:
    model: BaseFraudModel
    weight: float = 1.0


class EnsembleOfExpertsAdapter(BaseDriftAdapter):
    """Dynamic weighted pool of temporal experts updated via recent performance."""

    name = "ensemble_of_experts"

    def __init__(self, max_experts: int = 5, spawn_interval_days: int = 10, seed: int = 42) -> None:
        self.max_experts = max_experts
        self.spawn_interval_days = spawn_interval_days
        self.seed = seed
        self.feature_cols: list[str] = []
        self.experts: deque[_ExpertEntry] = deque(maxlen=max_experts)
        self._last_spawn_day: int = 0

    def initialize(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        initial_model: BaseFraudModel | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.experts.clear()
        base = initial_model or XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed)
        if initial_model is None:
            base.fit(train_df[feature_cols], train_df["is_fraud"].to_numpy(dtype=int))
        self.experts.append(_ExpertEntry(model=base, weight=1.0))
        self._last_spawn_day = 0

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        total_w = sum(e.weight for e in self.experts) or 1.0
        agg = np.zeros(len(df), dtype=np.float64)
        for e in self.experts:
            agg += (e.weight / total_w) * e.model.predict_proba(df[self.feature_cols])
        return np.clip(agg, 0.0, 1.0)

    def adapt(
        self,
        day_idx: int,
        recent_history_df: pd.DataFrame,
        drift_detected: bool,
    ) -> AdaptationStepResult:
        latest = recent_history_df.tail(1500)
        y_true = latest["is_fraud"].to_numpy(dtype=int)

        # Update existing expert weights using recent Brier accuracy
        if len(latest) > 10:
            for e in self.experts:
                p = e.model.predict_proba(latest[self.feature_cols])
                brier = float(np.mean((p - y_true) ** 2))
                e.weight = max(1e-3, e.weight * float(np.exp(-4.0 * brier)))

        spawned = False
        if (drift_detected or (day_idx - self._last_spawn_day) >= self.spawn_interval_days) and latest["is_fraud"].nunique() > 1:
            fresh = XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed + day_idx)
            fresh.fit(latest[self.feature_cols], y_true)
            max_w = max((e.weight for e in self.experts), default=1.0)
            self.experts.append(_ExpertEntry(model=fresh, weight=max_w))
            self._last_spawn_day = day_idx
            spawned = True

        # Normalize weights
        tot = sum(e.weight for e in self.experts) or 1.0
        for e in self.experts:
            e.weight /= tot

        return AdaptationStepResult(retrained=spawned, threshold=0.5, note=f"experts={len(self.experts)}")


class AdaptiveThresholdAdapter(BaseDriftAdapter):
    """Fixed base classifier with cost-aware dynamic threshold recalibration."""

    name = "adaptive_threshold"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.feature_cols: list[str] = []
        self.model: BaseFraudModel | None = None
        self.threshold: float = 0.5
        self.cost_matrix = CostMatrix()

    def initialize(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        initial_model: BaseFraudModel | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.model = initial_model or XGBoostModel(n_estimators=150, max_depth=5, seed=self.seed)
        if initial_model is None:
            self.model.fit(train_df[feature_cols], train_df["is_fraud"].to_numpy(dtype=int))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(df[self.feature_cols])

    def adapt(
        self,
        day_idx: int,
        recent_history_df: pd.DataFrame,
        drift_detected: bool,
    ) -> AdaptationStepResult:
        latest = recent_history_df.tail(2000)
        if latest["is_fraud"].nunique() > 1:
            probs = self.predict_proba(latest)
            new_thr, _ = optimize_threshold(
                latest["is_fraud"].to_numpy(dtype=int),
                probs,
                cost_matrix=self.cost_matrix,
            )
            self.threshold = new_thr
            return AdaptationStepResult(retrained=False, threshold=self.threshold, note="threshold_tuned")
        return AdaptationStepResult(retrained=False, threshold=self.threshold)


@dataclass
class PartialFitSGDModel:
    """Incremental logistic model supporting `partial_fit` for adversarial retraining."""

    scaler: StandardScaler = field(default_factory=StandardScaler)
    clf: SGDClassifier = field(
        default_factory=lambda: SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            random_state=42,
        )
    )
    pos_weight: float = 15.0
    _fitted: bool = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> PartialFitSGDModel:
        arr = np.nan_to_num(X.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xs = self.scaler.fit_transform(arr)
        pos = max(int(np.sum(y == 1)), 1)
        neg = max(int(np.sum(y == 0)), 1)
        self.pos_weight = min(25.0, float(neg / pos))
        sw = np.where(y == 1, self.pos_weight, 1.0)
        self.clf.partial_fit(Xs, y, classes=np.array([0, 1]), sample_weight=sw)
        self._fitted = True
        return self

    def partial_fit(self, X: pd.DataFrame, y: np.ndarray) -> PartialFitSGDModel:
        arr = np.nan_to_num(X.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xs = self.scaler.transform(arr)
        sw = np.where(y == 1, self.pos_weight, 1.0)
        self.clf.partial_fit(Xs, y, sample_weight=sw)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        arr = np.nan_to_num(X.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xs = self.scaler.transform(arr)
        return self.clf.predict_proba(Xs)[:, 1]


def build_adapter(strategy: str, seed: int = 42) -> BaseDriftAdapter:
    """Factory mapping strategy name to adapter instance."""
    mapping: dict[str, BaseDriftAdapter] = {
        "static_baseline": StaticBaselineAdapter(seed=seed),
        "periodic_retrain": PeriodicRetrainAdapter(seed=seed),
        "triggered_retrain": TriggeredRetrainAdapter(seed=seed),
        "online_learning": OnlineRiverAdapter(seed=seed),
        "ensemble_of_experts": EnsembleOfExpertsAdapter(seed=seed),
        "adaptive_threshold": AdaptiveThresholdAdapter(seed=seed),
    }
    if strategy not in mapping:
        raise ValueError(f"Unknown adaptation strategy '{strategy}'. Expected one of {list(mapping)}")
    return mapping[strategy]
