"""Causal temporal and velocity feature engineering for AEGIS."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_VELOCITY_WINDOWS_HOURS: tuple[int, ...] = (1, 6, 24, 168, 720)
DEFAULT_AMOUNT_WINDOWS_DAYS: tuple[int, ...] = (7, 30, 90)
DEFAULT_VELOCITY_ENTITIES: tuple[str, ...] = ("user_id", "card_id", "device_id")

_NS_PER_HOUR = 3_600 * 1_000_000_000
_NS_PER_DAY = 24 * _NS_PER_HOUR


def _entity_prefix_counts(
    ts_ns: np.ndarray,
    entity_codes: np.ndarray,
    windows_hours: tuple[int, ...],
    prefix: str,
) -> dict[str, np.ndarray]:
    """Compute strictly causal trailing transaction counts for one entity column."""
    n = len(ts_ns)
    out = {f"{prefix}_txn_count_{w}h": np.zeros(n, dtype=np.float32) for w in windows_hours}

    order = np.argsort(entity_codes, kind="mergesort")
    sorted_codes = entity_codes[order]
    sorted_ts = ts_ns[order]

    # Identify contiguous slices per entity in sorted order
    breaks = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))

    for s, e in zip(starts, ends, strict=True):
        if sorted_codes[s] < 0:
            continue
        g_ts = sorted_ts[s:e]
        g_idx = order[s:e]
        # Ensure chronological order inside group
        if len(g_ts) > 1 and np.any(np.diff(g_ts) < 0):
            sub = np.argsort(g_ts, kind="mergesort")
            g_ts = g_ts[sub]
            g_idx = g_idx[sub]

        # Strictly prior index (excludes current & simultaneous timestamps)
        right = np.searchsorted(g_ts, g_ts, side="left")
        for w in windows_hours:
            left = np.searchsorted(g_ts, g_ts - w * _NS_PER_HOUR, side="left")
            out[f"{prefix}_txn_count_{w}h"][g_idx] = (right - left).astype(np.float32)

    return out


def compute_velocity_features(
    df: pd.DataFrame,
    windows_hours: tuple[int, ...] = DEFAULT_VELOCITY_WINDOWS_HOURS,
    amount_windows_days: tuple[int, ...] = DEFAULT_AMOUNT_WINDOWS_DAYS,
    entities: tuple[str, ...] = DEFAULT_VELOCITY_ENTITIES,
    epsilon: float = 1e-6,
) -> pd.DataFrame:
    """Compute strictly causal temporal, velocity, and cyclical deviation features.

    Assumes `df` represents a chronologically ordered (or sortable) transaction log.
    Every feature at row `i` uses only transactions strictly preceding `timestamp[i]`.
    """
    if df.empty:
        return pd.DataFrame(index=df.index)

    work = df.copy()
    ts = pd.to_datetime(work["timestamp"], utc=True)
    ts_ns = ts.astype("int64").to_numpy()
    amounts = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    n = len(work)

    features: dict[str, np.ndarray] = {}

    # 1. Entity velocity counts (1h, 6h, 24h, 7d, 30d)
    entity_prefix_map = {"user_id": "user", "card_id": "card", "device_id": "device"}
    for ent in entities:
        if ent not in work.columns:
            continue
        codes = pd.Categorical(work[ent].astype(str)).codes
        pref = entity_prefix_map.get(ent, ent)
        features.update(_entity_prefix_counts(ts_ns, codes, windows_hours, pref))

    # 2. User-level rolling amount stats, z-score, time_since_last_txn, cyclical & repeat merchant
    amt_avgs = {d: np.zeros(n, dtype=np.float32) for d in amount_windows_days}
    amt_zscore = np.zeros(n, dtype=np.float32)
    time_since_last = np.full(n, 86400.0 * 30.0, dtype=np.float32)
    hour_dev = np.zeros(n, dtype=np.float32)
    dow_dev = np.zeros(n, dtype=np.float32)
    merchant_repeat = np.zeros(n, dtype=np.float32)

    hours = ts.dt.hour.to_numpy(dtype=np.float64) + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
    dows = ts.dt.dayofweek.to_numpy(dtype=np.float64)
    merchants = work["merchant_id"].astype(str).to_numpy()

    user_codes = pd.Categorical(work["user_id"].astype(str)).codes
    order = np.argsort(user_codes, kind="mergesort")
    sorted_codes = user_codes[order]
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

        g_amt = amounts[g_idx]
        g_hr = hours[g_idx]
        g_dow = dows[g_idx]
        g_m = merchants[g_idx]
        m = len(g_idx)

        # Prefix sums for O(1) window means & variances
        p_amt = np.concatenate(([0.0], np.cumsum(g_amt)))
        p_amt_sq = np.concatenate(([0.0], np.cumsum(g_amt * g_amt)))
        right = np.searchsorted(g_ts, g_ts, side="left")

        for d in amount_windows_days:
            left = np.searchsorted(g_ts, g_ts - d * _NS_PER_DAY, side="left")
            cnt = np.maximum(right - left, 0)
            sums = p_amt[right] - p_amt[left]
            avg = np.where(cnt > 0, sums / np.maximum(cnt, 1), g_amt)
            amt_avgs[d][g_idx] = avg.astype(np.float32)

        # Historical z-score across all strictly prior txns
        hist_cnt = right.astype(np.float64)
        hist_mean = np.where(hist_cnt > 0, p_amt[right] / np.maximum(hist_cnt, 1.0), g_amt)
        hist_ex2 = np.where(hist_cnt > 0, p_amt_sq[right] / np.maximum(hist_cnt, 1.0), g_amt * g_amt)
        hist_var = np.maximum(hist_ex2 - hist_mean * hist_mean, 0.0)
        hist_std = np.sqrt(hist_var) + epsilon
        z = np.where(hist_cnt >= 2, (g_amt - hist_mean) / hist_std, 0.0)
        amt_zscore[g_idx] = np.clip(z, -10.0, 25.0).astype(np.float32)

        # Time since last txn (seconds)
        if m > 1:
            dt_sec = np.diff(g_ts) / 1e9
            time_since_last[g_idx[1:]] = np.clip(dt_sec, 0.0, 86400.0 * 90.0).astype(np.float32)

        # Circular hour-of-day deviation (0..12 hours) & day-of-week deviation (0..3.5 days)
        hr_rad = 2.0 * np.pi * g_hr / 24.0
        dow_rad = 2.0 * np.pi * g_dow / 7.0
        p_sin_h = np.concatenate(([0.0], np.cumsum(np.sin(hr_rad))))
        p_cos_h = np.concatenate(([0.0], np.cumsum(np.cos(hr_rad))))
        p_sin_d = np.concatenate(([0.0], np.cumsum(np.sin(dow_rad))))
        p_cos_d = np.concatenate(([0.0], np.cumsum(np.cos(dow_rad))))

        mean_hr_rad = np.arctan2(p_sin_h[right], p_cos_h[right])
        ang_h = np.abs(np.arctan2(np.sin(hr_rad - mean_hr_rad), np.cos(hr_rad - mean_hr_rad)))
        hour_dev[g_idx] = np.where(right > 0, ang_h * (12.0 / np.pi), 0.0).astype(np.float32)

        mean_dow_rad = np.arctan2(p_sin_d[right], p_cos_d[right])
        ang_d = np.abs(np.arctan2(np.sin(dow_rad - mean_dow_rad), np.cos(dow_rad - mean_dow_rad)))
        dow_dev[g_idx] = np.where(right > 0, ang_d * (3.5 / np.pi), 0.0).astype(np.float32)

        # Causal repeat-merchant indicator
        seen_merchants: set[str] = set()
        for k in range(m):
            cur_m = g_m[k]
            if cur_m in seen_merchants:
                merchant_repeat[g_idx[k]] = 1.0
            seen_merchants.add(cur_m)

    for d in amount_windows_days:
        features[f"amount_avg_last_{d}d"] = amt_avgs[d]

    features["amount_zscore_vs_user_history"] = amt_zscore
    features["amount_ratio_vs_30d"] = (
        amounts / np.maximum(amt_avgs[30].astype(np.float64), 1.0)
    ).astype(np.float32)
    features["time_since_last_txn"] = time_since_last
    features["hour_of_day_deviation"] = hour_dev
    features["day_of_week_deviation"] = dow_dev
    features["merchant_repeat_indicator"] = merchant_repeat

    return pd.DataFrame(features, index=df.index)
