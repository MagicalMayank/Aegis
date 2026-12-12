"""Global and local SHAP explainability for AEGIS tree and ensemble models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.models.base import BaseFraudModel


def _unwrap_tree_estimator(model: Any) -> Any:
    """Extract underlying native tree booster from AEGIS wrappers or ensembles."""
    if hasattr(model, "models"):  # BlendingFraudEnsemble
        for sub in model.models:
            if getattr(sub, "name", "") in ("xgboost", "lightgbm", "catboost", "random_forest"):
                return _unwrap_tree_estimator(sub)
    if hasattr(model, "level0_models"):  # StackingFraudEnsemble
        for sub in model.level0_models:
            if getattr(sub, "name", "") in ("xgboost", "lightgbm", "catboost", "random_forest"):
                return _unwrap_tree_estimator(sub)
    if hasattr(model, "model") and model.model is not None:
        return model.model
    return model


class SHAPExplainer:
    """Computes TreeSHAP local force/waterfall payloads and global feature summaries."""

    def __init__(self, model: BaseFraudModel | Any, feature_columns: list[str]) -> None:
        self.model = model
        self.feature_columns = feature_columns
        self.estimator = _unwrap_tree_estimator(model)
        self._is_xgb = isinstance(self.estimator, (xgb.XGBModel, xgb.Booster))
        self.explainer: shap.TreeExplainer | None = None
        if not self._is_xgb:
            self.explainer = shap.TreeExplainer(self.estimator)

    def _prepare_df(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = X[self.feature_columns].astype(np.float32)
        return arr.fillna(0.0)

    def _compute_shap_matrix(self, frame: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Compute exact TreeSHAP matrix (n_rows, n_features) and scalar base value."""
        if self._is_xgb:
            booster = (
                self.estimator.get_booster()
                if isinstance(self.estimator, xgb.XGBModel)
                else self.estimator
            )
            dmat = xgb.DMatrix(frame.to_numpy(dtype=np.float32))
            contribs = booster.predict(dmat, pred_contribs=True)
            base_val = float(contribs[0, -1]) if len(contribs) > 0 else 0.0
            return contribs[:, :-1].astype(np.float64), base_val

        assert self.explainer is not None
        raw_vals = self.explainer.shap_values(frame)
        base = self.explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base_val = float(np.asarray(base).ravel()[-1])
        else:
            base_val = float(base)

        if isinstance(raw_vals, list):
            vals = np.asarray(raw_vals[-1], dtype=np.float64)
        else:
            arr = np.asarray(raw_vals, dtype=np.float64)
            vals = arr[:, :, -1] if arr.ndim == 3 else arr
        return vals, base_val

    def explain_transaction(
        self,
        X_row: pd.DataFrame,
        probability: float | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Compute local SHAP force/waterfall explanation for a single transaction."""
        frame = self._prepare_df(X_row.iloc[[0]])
        shap_arr, base_val = self._compute_shap_matrix(frame)
        row_shap = shap_arr[0]
        row_vals = frame.iloc[0].to_numpy(dtype=np.float64)

        if probability is None and hasattr(self.model, "predict_proba"):
            probability = float(self.model.predict_proba(frame)[0])

        contributions = []
        for fname, val, sv in zip(self.feature_columns, row_vals, row_shap, strict=True):
            contributions.append(
                {
                    "feature": fname,
                    "value": float(val),
                    "shap_value": float(sv),
                    "abs_shap": float(abs(sv)),
                    "direction": "risk_increasing" if sv >= 0 else "risk_decreasing",
                }
            )

        contributions.sort(key=lambda d: d["abs_shap"], reverse=True)
        return {
            "base_value": base_val,
            "prediction_prob": float(probability)
            if probability is not None
            else float(1.0 / (1.0 + np.exp(-(base_val + np.sum(row_shap))))),
            "total_shap": float(np.sum(row_shap)),
            "contributions": contributions[:top_k],
            "all_contributions": contributions,
        }

    def global_summary(self, X_sample: pd.DataFrame, max_features: int = 20) -> pd.DataFrame:
        """Compute global mean(|SHAP|) and directional summary across a sample."""
        frame = self._prepare_df(X_sample)
        shap_arr, _ = self._compute_shap_matrix(frame)

        rows = []
        for j, fname in enumerate(self.feature_columns):
            col_s = shap_arr[:, j]
            rows.append(
                {
                    "feature": fname,
                    "mean_abs_shap": float(np.mean(np.abs(col_s))),
                    "mean_shap": float(np.mean(col_s)),
                    "std_shap": float(np.std(col_s)),
                }
            )
        return (
            pd.DataFrame(rows)
            .sort_values("mean_abs_shap", ascending=False)
            .head(max_features)
            .reset_index(drop=True)
        )

    def dependence_data(
        self,
        X_sample: pd.DataFrame,
        feature_name: str,
        interaction_feature: str | None = None,
    ) -> dict[str, list[float]]:
        """Return x/y arrays for SHAP dependence plots."""
        if feature_name not in self.feature_columns:
            raise ValueError(f"Unknown feature '{feature_name}'")
        frame = self._prepare_df(X_sample)
        shap_arr, _ = self._compute_shap_matrix(frame)
        idx = self.feature_columns.index(feature_name)

        payload: dict[str, list[float]] = {
            "feature_values": frame[feature_name].astype(float).tolist(),
            "shap_values": shap_arr[:, idx].astype(float).tolist(),
        }
        if interaction_feature and interaction_feature in self.feature_columns:
            payload["interaction_values"] = frame[interaction_feature].astype(float).tolist()
        return payload

    def interaction_matrix(
        self,
        X_sample: pd.DataFrame,
        top_n_features: int = 10,
    ) -> dict[str, Any]:
        """Compute pairwise TreeSHAP interaction strengths for top features."""
        frame = self._prepare_df(X_sample.head(200))
        try:
            if self._is_xgb:
                booster = (
                    self.estimator.get_booster()
                    if isinstance(self.estimator, xgb.XGBModel)
                    else self.estimator
                )
                dmat = xgb.DMatrix(frame.to_numpy(dtype=np.float32))
                inter_raw = booster.predict(dmat, pred_interactions=True)
                inter_arr = inter_raw[:, :-1, :-1].astype(np.float64)
            else:
                assert self.explainer is not None
                inter = self.explainer.shap_interaction_values(frame)
                inter_arr = np.asarray(
                    inter[-1] if isinstance(inter, list) else inter, dtype=np.float64
                )
            mean_inter = np.mean(np.abs(inter_arr), axis=0)
        except Exception:
            shap_arr, _ = self._compute_shap_matrix(frame)
            mean_inter = np.abs(np.corrcoef(shap_arr, rowvar=False))
            mean_inter = np.nan_to_num(mean_inter, nan=0.0)

        diag = np.diag(mean_inter)
        top_idx = np.argsort(diag)[::-1][:top_n_features]
        names = [self.feature_columns[i] for i in top_idx]
        sub_mat = mean_inter[np.ix_(top_idx, top_idx)]
        return {"features": names, "matrix": np.round(sub_mat, 6).tolist()}
