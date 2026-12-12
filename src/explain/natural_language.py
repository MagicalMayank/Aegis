"""Natural-language analyst explanations & nearest historical fraud lookup."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class HistoricalFraudIndex:
    """Nearest-neighbor index over confirmed historical fraud cases for precedent counts."""

    def __init__(self, feature_columns: list[str], radius: float = 4.5) -> None:
        self.feature_columns = feature_columns
        self.radius = radius
        self.scaler = StandardScaler()
        self.nn: NearestNeighbors | None = None
        self.fraud_ids: list[str] = []
        self._fitted = False

    def fit(self, fraud_df: pd.DataFrame) -> HistoricalFraudIndex:
        if fraud_df.empty:
            self._fitted = False
            return self
        X = fraud_df[self.feature_columns].fillna(0.0).to_numpy(dtype=np.float64)
        Xs = self.scaler.fit_transform(X)
        self.nn = NearestNeighbors(n_neighbors=min(10, len(Xs)), metric="euclidean")
        self.nn.fit(Xs)
        self.fraud_ids = (
            fraud_df["transaction_id"].astype(str).tolist()
            if "transaction_id" in fraud_df.columns
            else [f"hist_{i}" for i in range(len(fraud_df))]
        )
        self._fitted = True
        return self

    def query_similar(
        self,
        x_row: pd.DataFrame,
        k: int = 5,
    ) -> dict[str, Any]:
        if not self._fitted or self.nn is None:
            return {"similar_count": 0, "nearest_ids": []}
        X = x_row[self.feature_columns].iloc[[0]].fillna(0.0).to_numpy(dtype=np.float64)
        Xs = self.scaler.transform(X)
        rad_neighbors = self.nn.radius_neighbors(Xs, radius=self.radius, return_distance=False)
        n_close = int(len(rad_neighbors[0]))
        _, indices = self.nn.kneighbors(Xs, n_neighbors=min(k, len(self.fraud_ids)))
        nearest = [self.fraud_ids[int(idx)] for idx in indices[0]]
        return {"similar_count": n_close, "nearest_ids": nearest}


class NaturalLanguageExplainer:
    """Converts top-3 SHAP attributions + transaction context into analyst-ready prose."""

    def __init__(self, fraud_index: HistoricalFraudIndex | None = None) -> None:
        self.fraud_index = fraud_index

    @staticmethod
    def _describe_feature(
        feature: str,
        value: float,
        direction: str,
        context: dict[str, Any],
    ) -> str:
        amt = float(context.get("amount", value))
        avg30 = float(context.get("amount_avg_last_30d", 0.0))

        if feature in ("amount", "log_amount", "amount_ratio_vs_30d", "amount_zscore_vs_user_history"):
            if avg30 > 1.0 and amt / avg30 >= 1.5:
                return f"amount (${amt:,.2f}) is {amt / avg30:.1f}x the user's 30-day average (${avg30:,.2f})"
            if feature == "amount_zscore_vs_user_history" and value > 1.5:
                return f"amount is {value:.1f} standard deviations above user spend history"
            return f"transaction amount (${amt:,.2f}) strongly shifts risk ({direction.replace('_', ' ')})"

        if feature in ("geo_speed_kmh", "geo_distance_from_last_km", "geographic_radius"):
            if feature == "geo_speed_kmh" and value > 500:
                return f"implied travel velocity of {value:,.0f} km/h from last transaction (geo-impossibility)"
            return f"merchant location is {value:,.0f} km from prior user activity"

        if feature in ("hour_of_day_deviation", "is_night_txn", "hour_sin", "hour_cos"):
            return f"transaction timing deviates by {value:.1f}h from the account's normal active window"

        if feature.startswith(("user_txn_count_", "card_txn_count_", "device_txn_count_")):
            window = feature.split("_")[-1]
            return f"burst velocity of {int(round(value))} transactions in the last {window}"

        if feature in ("shared_device_count", "shared_card_count"):
            ent = "device" if "device" in feature else "card"
            return f"shared {ent} linked across {int(round(value))} distinct accounts (ring signal)"

        if feature in ("device_fingerprint_changes", "is_new_device"):
            return "unrecognized or recently rotated device fingerprint (ATO indicator)"

        if feature.endswith("_fraud_rate") or feature.endswith("_fraud_rate_historical") or feature == "card_fraud_rate_at_merchant":
            return f"elevated historical fraud rate ({value:.1%}) on {feature.replace('_', ' ')}"

        if feature == "time_since_last_txn":
            return f"short interval ({value:.0f}s) since previous transaction"

        return f"{feature.replace('_', ' ')} = {value:.3g} ({direction.replace('_', ' ')})"

    def generate(
        self,
        shap_explanation: dict[str, Any],
        context_row: pd.DataFrame | dict[str, Any],
        top_k: int = 3,
    ) -> str:
        """Build a concise natural-language rationale from top-3 SHAP contributors."""
        ctx = context_row.iloc[0].to_dict() if isinstance(context_row, pd.DataFrame) else dict(context_row)
        prob = float(shap_explanation["prediction_prob"])
        contribs = shap_explanation.get("contributions", [])

        if prob >= 0.5:
            drivers = [c for c in contribs if c["shap_value"] > 0][:top_k] or contribs[:top_k]
            header = f"Flagged at {prob:.1%} fraud risk because: "
        else:
            drivers = [c for c in contribs if c["shap_value"] < 0][:top_k] or contribs[:top_k]
            header = f"Cleared at {prob:.1%} low fraud risk because: "

        clauses = [
            self._describe_feature(d["feature"], float(d["value"]), str(d["direction"]), ctx)
            for d in drivers
        ]
        body = "; ".join(clauses)

        if prob >= 0.5 and self.fraud_index is not None and isinstance(context_row, pd.DataFrame):
            sim = self.fraud_index.query_similar(context_row)
            if sim["similar_count"] > 0:
                body += f"; similar to {sim['similar_count']} confirmed historical fraud cases"

        return header + body + "."
