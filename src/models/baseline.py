"""Tier 1 baseline models: Logistic Regression, Decision Tree (with rules), Naive Bayes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.models.base import BaseFraudModel


def _to_clean_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class LogisticRegressionModel(BaseFraudModel):
    """Scaled L2 Logistic Regression baseline."""

    name = "logistic_regression"
    tier = "tier1_baseline"

    def __init__(self, C: float = 1.0, max_iter: int = 1000, seed: int = 42) -> None:
        self.C = C
        self.max_iter = max_iter
        self.seed = seed
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=C,
                        class_weight="balanced",
                        max_iter=max_iter,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> LogisticRegressionModel:
        self.pipeline.fit(_to_clean_array(X), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(_to_clean_array(X))[:, 1]

    def get_params(self) -> dict[str, Any]:
        return {"C": self.C, "max_iter": self.max_iter, "class_weight": "balanced"}


class DecisionTreeRuleModel(BaseFraudModel):
    """Interpretable Decision Tree with explicit rule-extraction support."""

    name = "decision_tree"
    tier = "tier1_baseline"

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 50,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.feature_names: list[str] = []
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=seed,
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> DecisionTreeRuleModel:
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        else:
            self.feature_names = [f"f_{i}" for i in range(X.shape[1])]
        self.model.fit(_to_clean_array(X), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.model.predict_proba(_to_clean_array(X))[:, 1]

    def extract_rules(self, max_depth: int | None = None) -> str:
        """Export human-readable if/then fraud decision rules."""
        return export_text(
            self.model,
            feature_names=self.feature_names or None,
            max_depth=max_depth or self.max_depth,
        )

    def get_params(self) -> dict[str, Any]:
        return {
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "class_weight": "balanced",
        }


class NaiveBayesModel(BaseFraudModel):
    """Gaussian Naive Bayes baseline with feature standardization."""

    name = "naive_bayes"
    tier = "tier1_baseline"

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB(var_smoothing=var_smoothing)),
            ]
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> NaiveBayesModel:
        self.pipeline.fit(_to_clean_array(X), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(_to_clean_array(X))[:, 1]

    def get_params(self) -> dict[str, Any]:
        return {"var_smoothing": self.var_smoothing}
