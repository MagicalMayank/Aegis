"""Causal & Bayesian-smoothed historical entity fraud-rate aggregates."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

AGGREGATE_FEATURE_SPECS: tuple[tuple[str, str], ...] = (
    ("merchant_id", "merchant_fraud_rate_historical"),
    ("card_merchant_pair", "card_fraud_rate_at_merchant"),
    ("device_id", "device_fraud_rate"),
    ("ip_address", "ip_fraud_rate"),
    ("email_domain", "email_domain_fraud_rate"),
)


def _attach_composite_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df
    if "card_merchant_pair" not in out.columns:
        out = out.copy()
        out["card_merchant_pair"] = out["card_id"].astype(str) + "|" + out["merchant_id"].astype(str)
    return out


def _causal_smoothed_rate(
    keys: np.ndarray,
    ts_ns: np.ndarray,
    labels: np.ndarray,
    prior_weight: float,
    prior_rate: float,
) -> np.ndarray:
    """Compute strictly causal smoothed fraud rate per entity key.

    At row `i` with timestamp `t`, only rows with the same entity key and strictly
    earlier timestamps (`ts < t`) contribute to historical fraud count and total count.
    """
    n = len(keys)
    rates = np.full(n, prior_rate, dtype=np.float32)

    codes = pd.Categorical(keys).codes
    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]
    breaks = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))

    for s, e in zip(starts, ends, strict=True):
        g_idx = order[s:e]
        g_ts = ts_ns[g_idx]
        if len(g_ts) > 1 and np.any(np.diff(g_ts) < 0):
            sub = np.argsort(g_ts, kind="mergesort")
            g_idx = g_idx[sub]
            g_ts = g_ts[sub]

        g_y = labels[g_idx]
        right = np.searchsorted(g_ts, g_ts, side="left")
        p_fraud = np.concatenate(([0.0], np.cumsum(g_y)))
        prior_fraud = p_fraud[right]
        prior_cnt = right.astype(np.float64)
        smoothed = (prior_fraud + prior_weight * prior_rate) / (prior_cnt + prior_weight)
        rates[g_idx] = smoothed.astype(np.float32)

    return rates


@dataclass
class EntityRiskAggregator:
    """Fits historical entity risk rates for inference or computes causal training rates."""

    prior_weight: float = 20.0
    prior_rate: float = 0.015
    entity_stats: dict[str, dict[str, tuple[int, float]]] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, target_col: str = "is_fraud") -> EntityRiskAggregator:
        """Aggregate entity fraud counts from a labeled historical training split."""
        if df.empty or target_col not in df.columns:
            self.entity_stats = {}
            return self

        work = _attach_composite_keys(df)
        self.prior_rate = float(work[target_col].mean()) if len(work) > 0 else self.prior_rate
        stats: dict[str, dict[str, tuple[int, float]]] = {}

        for key_col, _ in AGGREGATE_FEATURE_SPECS:
            if key_col not in work.columns:
                continue
            grouped = (
                work.groupby(work[key_col].astype(str))[target_col]
                .agg(["count", "sum"])
                .itertuples(index=True, name=None)
            )
            stats[key_col] = {str(k): (int(cnt), float(fsum)) for k, cnt, fsum in grouped}

        self.entity_stats = stats
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map fitted Bayesian-smoothed fraud rates onto unseen transactions."""
        if df.empty:
            return pd.DataFrame(index=df.index)

        work = _attach_composite_keys(df)
        out: dict[str, np.ndarray] = {}
        pw = self.prior_weight
        pr = self.prior_rate

        for key_col, feat_name in AGGREGATE_FEATURE_SPECS:
            mapping = self.entity_stats.get(key_col, {})
            keys = work[key_col].astype(str).to_numpy()
            vals = np.empty(len(work), dtype=np.float32)
            for i, k in enumerate(keys):
                cnt, fsum = mapping.get(k, (0, 0.0))
                vals[i] = (fsum + pw * pr) / (cnt + pw)
            out[feat_name] = vals

        return pd.DataFrame(out, index=df.index)

    def compute_causal_features(
        self,
        df: pd.DataFrame,
        target_col: str = "is_fraud",
    ) -> pd.DataFrame:
        """Compute strictly causal smoothed fraud rates across a chronological training log."""
        if df.empty:
            return pd.DataFrame(index=df.index)
        if target_col not in df.columns:
            return self.transform(df)

        work = _attach_composite_keys(df)
        ts_ns = pd.to_datetime(work["timestamp"], utc=True).astype("int64").to_numpy()
        labels = pd.to_numeric(work[target_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        out: dict[str, np.ndarray] = {}
        for key_col, feat_name in AGGREGATE_FEATURE_SPECS:
            keys = work[key_col].astype(str).to_numpy()
            out[feat_name] = _causal_smoothed_rate(
                keys=keys,
                ts_ns=ts_ns,
                labels=labels,
                prior_weight=self.prior_weight,
                prior_rate=self.prior_rate,
            )

        return pd.DataFrame(out, index=df.index)
