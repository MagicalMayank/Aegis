"""Counterfactual recourse generation via DiCE (genetic method)."""

from __future__ import annotations

from typing import Any

import dice_ml
import numpy as np
import pandas as pd

from src.models.base import BaseFraudModel


class _DiCEProbabilityAdapter:
    """Adapts a 1D-probability BaseFraudModel into sklearn's 2-column predict_proba API."""

    def __init__(self, model: BaseFraudModel, feature_columns: list[str]) -> None:
        self.model = model
        self.feature_columns = feature_columns
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_columns)
        p1 = np.clip(self.model.predict_proba(X[self.feature_columns]), 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class CounterfactualExplainer:
    """Generates minimal counterfactual changes via DiCE genetic search."""

    DEFAULT_MUTABLE_FEATURES: tuple[str, ...] = (
        "amount",
        "log_amount",
        "amount_ratio_vs_30d",
        "hour_of_day_deviation",
        "merchant_category_code",
        "is_new_device",
        "geo_distance_from_last_km",
    )

    def __init__(
        self,
        model: BaseFraudModel,
        reference_df: pd.DataFrame,
        feature_columns: list[str],
        outcome_name: str = "is_fraud",
        mutable_features: list[str] | None = None,
    ) -> None:
        self.model = model
        self.feature_columns = feature_columns
        self.outcome_name = outcome_name

        candidates = mutable_features or list(self.DEFAULT_MUTABLE_FEATURES)
        self.mutable_features = [f for f in candidates if f in feature_columns]
        if not self.mutable_features:
            self.mutable_features = feature_columns[:3]

        ref = reference_df[feature_columns].copy().fillna(0.0)
        ref[outcome_name] = (
            reference_df[outcome_name].astype(int)
            if outcome_name in reference_df.columns
            else (model.predict_proba(ref) >= 0.5).astype(int)
        )
        # Keep a compact reference window so DiCE genetic initialization stays fast
        if len(ref) > 1500:
            ref = ref.sample(n=1500, random_state=42)

        continuous = [c for c in feature_columns if not c.endswith("_code")]
        self._dice_data = dice_ml.Data(
            dataframe=ref,
            continuous_features=continuous,
            outcome_name=outcome_name,
        )
        adapter = _DiCEProbabilityAdapter(model, feature_columns)
        self._dice_model = dice_ml.Model(model=adapter, backend="sklearn", model_type="classifier")
        self._dice = dice_ml.Dice(self._dice_data, self._dice_model, method="genetic")

    def explain_counterfactuals(
        self,
        query_row: pd.DataFrame,
        total_cfs: int = 3,
        desired_class: int = 0,
    ) -> dict[str, Any]:
        """Find minimal feature changes that flip a prediction toward `desired_class`."""
        query = query_row[self.feature_columns].iloc[[0]].fillna(0.0).copy()
        orig_prob = float(self.model.predict_proba(query)[0])

        try:
            cf_result = self._dice.generate_counterfactuals(
                query,
                total_CFs=total_cfs,
                desired_class=desired_class,
                features_to_vary=self.mutable_features,
            )
            cf_df = cf_result.cf_examples_list[0].final_cfs_df
        except Exception as exc:
            return {
                "original_probability": orig_prob,
                "counterfactuals": [],
                "status": f"no_valid_counterfactual_found ({exc})",
            }

        if cf_df is None or cf_df.empty:
            return {
                "original_probability": orig_prob,
                "counterfactuals": [],
                "status": "empty_counterfactuals",
            }

        cf_features = cf_df[self.feature_columns]
        new_probs = self.model.predict_proba(cf_features)
        orig_vals = query.iloc[0]

        items: list[dict[str, Any]] = []
        for idx in range(len(cf_features)):
            row = cf_features.iloc[idx]
            changes: dict[str, dict[str, float]] = {}
            summary_parts: list[str] = []
            for feat in self.mutable_features:
                v0 = float(orig_vals[feat])
                v1 = float(row[feat])
                if abs(v1 - v0) > 1e-3:
                    changes[feat] = {"from": round(v0, 4), "to": round(v1, 4)}
                    summary_parts.append(f"{feat}: {v0:.2f} -> {v1:.2f}")

            new_p = float(new_probs[idx])
            items.append(
                {
                    "changes": changes,
                    "new_probability": round(new_p, 4),
                    "summary": (
                        f"Adjust {', '.join(summary_parts)} -> risk moves from {orig_prob:.1%} to {new_p:.1%}"
                        if summary_parts
                        else f"Risk moves from {orig_prob:.1%} to {new_p:.1%}"
                    ),
                }
            )

        return {
            "original_probability": round(orig_prob, 4),
            "counterfactuals": items,
            "status": "ok",
        }
