"""End-to-end causal feature engineering pipeline for training and inference."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.aggregation import EntityRiskAggregator
from src.features.behavioral import compute_behavioral_features
from src.features.graph import EntityGraphBuilder
from src.features.velocity import compute_velocity_features

DEFAULT_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "merchant_category",
    "payment_method",
    "email_domain",
)


@dataclass
class FeaturePipeline:
    """Composes velocity, behavioral, graph, and entity-aggregate features cleanly."""

    prior_weight: float = 20.0
    prior_fraud_rate: float = 0.015
    pagerank_alpha: float = 0.85
    graph_builder: EntityGraphBuilder = field(init=False)
    aggregator: EntityRiskAggregator = field(init=False)
    category_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)
    _is_fitted: bool = False

    def __post_init__(self) -> None:
        self.graph_builder = EntityGraphBuilder(pagerank_alpha=self.pagerank_alpha)
        self.aggregator = EntityRiskAggregator(
            prior_weight=self.prior_weight,
            prior_rate=self.prior_fraud_rate,
        )

    @staticmethod
    def _base_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
        ts = pd.to_datetime(df["timestamp"], utc=True)
        hours = ts.dt.hour.to_numpy(dtype=np.float64) + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
        dows = ts.dt.dayofweek.to_numpy(dtype=np.float64)
        amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        return pd.DataFrame(
            {
                "amount": amounts.astype(np.float32),
                "log_amount": np.log1p(np.maximum(amounts, 0.0)).astype(np.float32),
                "hour_sin": np.sin(2.0 * np.pi * hours / 24.0).astype(np.float32),
                "hour_cos": np.cos(2.0 * np.pi * hours / 24.0).astype(np.float32),
                "dow_sin": np.sin(2.0 * np.pi * dows / 7.0).astype(np.float32),
                "dow_cos": np.cos(2.0 * np.pi * dows / 7.0).astype(np.float32),
                "is_weekend": (dows >= 5).astype(np.float32),
                "is_night_txn": ((hours >= 0) & (hours < 6)).astype(np.float32),
                "is_card_present": pd.to_numeric(df["is_card_present"], errors="coerce")
                .fillna(0)
                .to_numpy(dtype=np.float32),
            },
            index=df.index,
        )

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        out: dict[str, np.ndarray] = {}
        for col in DEFAULT_CATEGORICAL_COLUMNS:
            vals = df[col].astype(str) if col in df.columns else pd.Series("unknown", index=df.index)
            if fit:
                uniq = sorted(vals.unique().tolist())
                self.category_maps[col] = {val: idx for idx, val in enumerate(uniq)}
            mapping = self.category_maps.get(col, {})
            out[f"{col}_code"] = vals.map(lambda x, m=mapping: m.get(x, -1)).to_numpy(dtype=np.int32)
        return pd.DataFrame(out, index=df.index)

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit graph, entity aggregates, and encodings on training data without future leakage."""
        ordered = train_df.copy()
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True)
        ordered = ordered.sort_values("timestamp").reset_index(drop=True)

        base = self._base_transaction_features(ordered)
        cats = self._encode_categoricals(ordered, fit=True)
        vel = compute_velocity_features(ordered)
        beh = compute_behavioral_features(ordered)

        self.graph_builder.fit(ordered)
        grp = self.graph_builder.transform(ordered)

        self.aggregator.fit(ordered)
        agg = self.aggregator.compute_causal_features(ordered)

        features = pd.concat([base, cats, vel, beh, grp, agg], axis=1)
        self.feature_columns = features.columns.tolist()
        self._is_fitted = True

        meta = ordered[["transaction_id", "timestamp", "user_id", "merchant_id", "is_fraud"]].copy()
        return pd.concat([meta, features], axis=1)

    def transform(
        self,
        df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Transform validation/test/scoring dataframe using fitted graph and aggregates.

        If `history_df` is supplied, velocity and behavioral histories are computed cleanly
        across `[history_df, df]` so boundary rows have full historical context without leakage.
        """
        if not self._is_fitted:
            raise RuntimeError("FeaturePipeline must be fitted via fit_transform() before transform()")

        work = df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        work = work.sort_values("timestamp").reset_index(drop=True)

        if history_df is not None and not history_df.empty:
            hist = history_df.copy()
            hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
            hist["_is_target_slice"] = False
            work["_is_target_slice"] = True
            combined = pd.concat([hist, work], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
            mask = combined["_is_target_slice"].to_numpy()
            vel = compute_velocity_features(combined).loc[mask].reset_index(drop=True)
            beh = compute_behavioral_features(combined).loc[mask].reset_index(drop=True)
            work = work.drop(columns=["_is_target_slice"])
        else:
            vel = compute_velocity_features(work)
            beh = compute_behavioral_features(work)

        base = self._base_transaction_features(work)
        cats = self._encode_categoricals(work, fit=False)
        grp = self.graph_builder.transform(work)
        agg = self.aggregator.transform(work)

        features = pd.concat([base, cats, vel, beh, grp, agg], axis=1)
        features = features[self.feature_columns]

        cols = [c for c in ("transaction_id", "timestamp", "user_id", "merchant_id", "is_fraud") if c in work.columns]
        meta = work[cols].copy()
        return pd.concat([meta, features], axis=1)

    def build_online_features(
        self,
        txn: dict[str, object],
        online_state: dict[str, float],
    ) -> pd.DataFrame:
        """Construct a single-row feature vector from an incoming payload + Redis online state."""
        if not self._is_fitted:
            raise RuntimeError("FeaturePipeline must be fitted before online scoring")

        ts = pd.Timestamp(txn.get("timestamp") or pd.Timestamp.utcnow())
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        hour = float(ts.hour) + float(ts.minute) / 60.0
        dow = float(ts.dayofweek)
        amt = max(float(txn.get("amount", 0.0) or 0.0), 0.0)

        row_vals: dict[str, float] = {col: float(online_state.get(col, 0.0)) for col in self.feature_columns}

        # Base transaction features
        row_vals["amount"] = amt
        row_vals["log_amount"] = float(np.log1p(amt))
        row_vals["hour_sin"] = float(np.sin(2.0 * np.pi * hour / 24.0))
        row_vals["hour_cos"] = float(np.cos(2.0 * np.pi * hour / 24.0))
        row_vals["dow_sin"] = float(np.sin(2.0 * np.pi * dow / 7.0))
        row_vals["dow_cos"] = float(np.cos(2.0 * np.pi * dow / 7.0))
        row_vals["is_weekend"] = 1.0 if dow >= 5.0 else 0.0
        row_vals["is_night_txn"] = 1.0 if 0.0 <= hour < 6.0 else 0.0
        row_vals["is_card_present"] = float(txn.get("is_card_present", 0) or 0)

        # Categorical codes
        for col in DEFAULT_CATEGORICAL_COLUMNS:
            mapping = self.category_maps.get(col, {})
            val = str(txn.get(col, "unknown") or "unknown")
            row_vals[f"{col}_code"] = float(mapping.get(val, -1))

        # O(1) graph & entity risk lookups
        s = self.graph_builder.stats
        uid = str(txn.get("user_id", ""))
        mid = str(txn.get("merchant_id", ""))
        did = str(txn.get("device_id") or f"dev_{uid}")
        cid = str(txn.get("card_id") or f"card_{uid}")
        nu, nm, nd = f"user:{uid}", f"merchant:{mid}", f"device:{did}"

        cid_comm = s.community_id.get(nu, -1)
        row_vals["user_degree_centrality"] = float(s.degree_centrality.get(nu, 0.0))
        row_vals["device_degree_centrality"] = float(s.degree_centrality.get(nd, 0.0))
        row_vals["user_betweenness_centrality"] = float(s.betweenness_centrality.get(nu, 0.0))
        row_vals["user_pagerank"] = float(s.pagerank.get(nu, 0.0))
        row_vals["merchant_pagerank"] = float(s.pagerank.get(nm, 0.0))
        row_vals["user_triangle_count"] = float(s.triangles.get(nu, 0))
        row_vals["graph_community_id"] = float(cid_comm)
        row_vals["graph_community_size"] = float(s.community_sizes.get(cid_comm, 1) if cid_comm >= 0 else 1)
        row_vals["shared_device_count"] = float(s.shared_device_users.get(did, 1))
        row_vals["shared_card_count"] = float(s.shared_card_users.get(cid, 1))

        pw = self.aggregator.prior_weight
        pr = self.aggregator.prior_rate
        stats_map = self.aggregator.entity_stats
        lookup_keys = {
            "merchant_fraud_rate_historical": ("merchant_id", mid),
            "card_fraud_rate_at_merchant": ("card_merchant_pair", f"{cid}|{mid}"),
            "device_fraud_rate": ("device_id", did),
            "ip_fraud_rate": ("ip_address", str(txn.get("ip_address", "192.168.1.1"))),
            "email_domain_fraud_rate": ("email_domain", str(txn.get("email_domain", "gmail.com"))),
        }
        for feat_name, (key_col, key_val) in lookup_keys.items():
            cnt, fsum = stats_map.get(key_col, {}).get(key_val, (0, 0.0))
            row_vals[feat_name] = float((fsum + pw * pr) / (cnt + pw))

        # Refresh amount ratio against cached 30d average if available
        avg30 = float(online_state.get("amount_avg_last_30d", amt))
        if "amount_ratio_vs_30d" in row_vals:
            row_vals["amount_ratio_vs_30d"] = amt / max(avg30, 1.0)

        arr = np.array([[row_vals[c] for c in self.feature_columns]], dtype=np.float32)
        return pd.DataFrame(arr, columns=self.feature_columns)
