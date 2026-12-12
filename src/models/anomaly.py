"""Tier 3 unsupervised/semi-supervised anomaly detectors (IF, LOF, OCSVM, Autoencoder)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from src.models.base import BaseFraudModel


def _to_clean_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _select_normal_subset(
    X: np.ndarray,
    y: np.ndarray | None,
    max_samples: int | None,
    seed: int,
) -> np.ndarray:
    if y is not None and np.any(y == 0):
        X_norm = X[y == 0]
    else:
        X_norm = X
    if max_samples is not None and len(X_norm) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_norm), size=max_samples, replace=False)
        X_norm = X_norm[idx]
    return X_norm


class _BaseScoreAnomalyModel(BaseFraudModel):
    """Maps raw continuous anomaly scores to [0, 1] probabilities anchored on normal quantiles."""

    tier = "tier3_anomaly"

    def __init__(self) -> None:
        self._center: float = 0.0
        self._scale: float = 1.0

    def _fit_score_normalizer(self, normal_scores: np.ndarray) -> None:
        self._center = float(np.quantile(normal_scores, 0.95))
        iqr = float(np.quantile(normal_scores, 0.75) - np.quantile(normal_scores, 0.25))
        std = float(np.std(normal_scores))
        self._scale = max(iqr, std, 1e-4)

    def _scores_to_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        z = np.clip((raw_scores - self._center) / self._scale, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-z))


class IsolationForestModel(_BaseScoreAnomalyModel):
    """Isolation Forest anomaly detector."""

    name = "isolation_forest"

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.015,
        max_samples: int | str = "auto",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.seed = seed
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            n_jobs=-1,
            random_state=seed,
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> IsolationForestModel:
        X_arr = _to_clean_array(X)
        y_arr = np.asarray(y, dtype=int) if y is not None else None
        X_norm = _select_normal_subset(X_arr, y_arr, max_samples=None, seed=self.seed)
        X_scaled = self.scaler.fit_transform(X_norm)
        self.model.fit(X_scaled)
        raw_norm = -self.model.decision_function(X_scaled)
        self._fit_score_normalizer(raw_norm)
        return self

    def _ensure_leaf_cache(self) -> list[tuple[Any, np.ndarray, np.ndarray]]:
        cache = getattr(self, "_leaf_cache", None)
        if cache is not None:
            return cache
        tables: list[tuple[Any, np.ndarray, np.ndarray]] = []
        n_features_in = getattr(self.model, "n_features_in_", None)
        for tree, feats in zip(self.model.estimators_, self.model.estimators_features_, strict=True):
            t = tree.tree_
            node_depth = np.zeros(t.node_count, dtype=np.float64)
            stack = [(0, 0)]
            while stack:
                nid, d = stack.pop()
                node_depth[nid] = d
                if t.children_left[nid] != -1:
                    stack.append((int(t.children_left[nid]), d + 1))
                    stack.append((int(t.children_right[nid]), d + 1))
            leaf_scores = node_depth + _average_path_length(t.n_node_samples)
            all_feats = n_features_in is not None and len(feats) == n_features_in
            tables.append((t, None if all_feats else feats, leaf_scores))
        self._leaf_cache = tables
        self._c_max = float(_average_path_length([self.model._max_samples])[0])
        return tables

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(_to_clean_array(X)).astype(np.float32)
        if len(X_scaled) < 512:
            tables = self._ensure_leaf_cache()
            depths = np.zeros(len(X_scaled), dtype=np.float64)
            for t, feats, leaf_scores in tables:
                X_sub = X_scaled if feats is None else X_scaled[:, feats]
                depths += leaf_scores[t.apply(X_sub)]
            raw = -(2.0 ** (-depths / (len(tables) * self._c_max))) - self.model.offset_
        else:
            raw = -self.model.decision_function(X_scaled)
        return self._scores_to_proba(raw)

    def get_params(self) -> dict[str, Any]:
        return {"n_estimators": self.n_estimators, "contamination": self.contamination}


class LocalOutlierFactorModel(_BaseScoreAnomalyModel):
    """Novelty-mode Local Outlier Factor detector."""

    name = "local_outlier_factor"

    def __init__(
        self,
        n_neighbors: int = 35,
        contamination: float = 0.015,
        max_fit_samples: int = 25000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.max_fit_samples = max_fit_samples
        self.seed = seed
        self.scaler = RobustScaler()
        self.model: LocalOutlierFactor | None = None

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> LocalOutlierFactorModel:
        X_arr = _to_clean_array(X)
        y_arr = np.asarray(y, dtype=int) if y is not None else None
        X_norm = _select_normal_subset(X_arr, y_arr, max_samples=self.max_fit_samples, seed=self.seed)
        X_scaled = self.scaler.fit_transform(X_norm)
        eff_k = min(self.n_neighbors, max(2, len(X_scaled) - 1))
        self.model = LocalOutlierFactor(
            n_neighbors=eff_k,
            novelty=True,
            contamination=self.contamination,
            n_jobs=-1,
        )
        self.model.fit(X_scaled)
        raw_norm = -self.model.decision_function(X_scaled)
        self._fit_score_normalizer(raw_norm)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LocalOutlierFactorModel must be fitted first")
        X_scaled = self.scaler.transform(_to_clean_array(X))
        raw = -self.model.decision_function(X_scaled)
        return self._scores_to_proba(raw)

    def get_params(self) -> dict[str, Any]:
        return {"n_neighbors": self.n_neighbors, "max_fit_samples": self.max_fit_samples}


class OneClassSVMModel(_BaseScoreAnomalyModel):
    """RBF One-Class SVM trained on a bounded normal sample for tractable scaling."""

    name = "one_class_svm"

    def __init__(
        self,
        nu: float = 0.02,
        gamma: str = "scale",
        max_fit_samples: int = 12000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.nu = nu
        self.gamma = gamma
        self.max_fit_samples = max_fit_samples
        self.seed = seed
        self.scaler = RobustScaler()
        self.model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> OneClassSVMModel:
        X_arr = _to_clean_array(X)
        y_arr = np.asarray(y, dtype=int) if y is not None else None
        X_norm = _select_normal_subset(X_arr, y_arr, max_samples=self.max_fit_samples, seed=self.seed)
        X_scaled = self.scaler.fit_transform(X_norm)
        self.model.fit(X_scaled)
        raw_norm = -self.model.decision_function(X_scaled)
        self._fit_score_normalizer(raw_norm)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(_to_clean_array(X))
        raw = -self.model.decision_function(X_scaled)
        return self._scores_to_proba(raw)

    def get_params(self) -> dict[str, Any]:
        return {"nu": self.nu, "gamma": self.gamma, "max_fit_samples": self.max_fit_samples}


class AutoencoderModel(_BaseScoreAnomalyModel):
    """PyTorch-trained MLP Autoencoder with zero-dependency NumPy inference."""

    name = "autoencoder"

    def __init__(
        self,
        epochs: int = 20,
        batch_size: int = 512,
        learning_rate: float = 1e-3,
        dropout: float = 0.15,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.seed = seed
        self.scaler = RobustScaler()
        self.net: Any = None
        self._numpy_layers: list[tuple[np.ndarray, np.ndarray, bool]] = []

    def export_numpy_weights(self) -> None:
        """Extract dense linear weights from PyTorch module for Torch-free serving."""
        if self.net is None:
            return
        import torch.nn as nn

        layers: list[tuple[np.ndarray, np.ndarray, bool]] = []
        linears = [m for m in list(self.net.encoder) + list(self.net.decoder) if isinstance(m, nn.Linear)]
        for i, layer in enumerate(linears):
            w = layer.weight.detach().cpu().numpy().astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            apply_relu = i < (len(linears) - 1)
            layers.append((w, b, apply_relu))
        self._numpy_layers = layers
        self.net = None

    def _reconstruction_errors(self, X_scaled: np.ndarray) -> np.ndarray:
        layers = getattr(self, "_numpy_layers", None)
        if layers:
            h = X_scaled.astype(np.float32)
            for w, b, apply_relu in layers:
                h = h @ w.T + b
                if apply_relu:
                    h = np.maximum(h, 0.0)
            return np.mean((h - X_scaled) ** 2, axis=1)

        if self.net is None:
            raise RuntimeError("AutoencoderModel must be fitted first")
        import torch

        self.net.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(X_scaled.astype(np.float32))
            recon = self.net(tensor_x)
            mse = torch.mean((recon - tensor_x) ** 2, dim=1)
        return mse.cpu().numpy()

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> AutoencoderModel:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        class _TabularAutoencoderNet(nn.Module):
            def __init__(self, input_dim: int, dropout: float = 0.15) -> None:
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 64),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, 16),
                    nn.ReLU(),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(16, 32),
                    nn.ReLU(),
                    nn.Linear(32, 64),
                    nn.ReLU(),
                    nn.Linear(64, input_dim),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.decoder(self.encoder(x))

        torch.manual_seed(self.seed)
        X_arr = _to_clean_array(X)
        y_arr = np.asarray(y, dtype=int) if y is not None else None
        X_norm = _select_normal_subset(X_arr, y_arr, max_samples=None, seed=self.seed)
        X_scaled = np.clip(self.scaler.fit_transform(X_norm), -10.0, 10.0).astype(np.float32)

        self.net = _TabularAutoencoderNet(input_dim=X_scaled.shape[1], dropout=self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_scaled)),
            batch_size=min(self.batch_size, max(16, len(X_scaled))),
            shuffle=True,
        )

        self.net.train()
        for _ in range(self.epochs):
            for (batch_x,) in loader:
                opt.zero_grad()
                recon = self.net(batch_x)
                loss = loss_fn(recon, batch_x)
                loss.backward()
                opt.step()

        self.export_numpy_weights()
        norm_err = self._reconstruction_errors(X_scaled)
        self._fit_score_normalizer(norm_err)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_scaled = np.clip(self.scaler.transform(_to_clean_array(X)), -10.0, 10.0).astype(np.float32)
        err = self._reconstruction_errors(X_scaled)
        return self._scores_to_proba(err)

    def get_params(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "dropout": self.dropout,
        }
