"""Causal user behavioral profiling features for AEGIS."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

_EARTH_RADIUS_KM = 6371.0
_DEG_TO_RAD = math.pi / 180.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    phi1 = lat1 * _DEG_TO_RAD
    lam1 = lon1 * _DEG_TO_RAD
    phi2 = lat2 * _DEG_TO_RAD
    lam2 = lon2 * _DEG_TO_RAD
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = math.sin(dphi * 0.5) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam * 0.5) ** 2
    if a <= 0.0:
        return 0.0
    if a >= 1.0:
        return _EARTH_RADIUS_KM * math.pi
    return 2.0 * _EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def compute_behavioral_features(
    df: pd.DataFrame,
    recent_window_days: int = 30,
) -> pd.DataFrame:
    """Compute strictly causal per-user behavioral & geo-mobility features."""
    if df.empty:
        return pd.DataFrame(index=df.index)

    n = len(df)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    ts_sec = (ts.astype("int64") // 1_000_000_000).to_numpy()
    amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    cats = df["merchant_category"].astype(str).to_numpy()
    devices = df["device_id"].astype(str).to_numpy()
    payments = df["payment_method"].astype(str).to_numpy()
    lats = pd.to_numeric(df["latitude"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    lons = pd.to_numeric(df["longitude"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    user_ltv = np.zeros(n, dtype=np.float32)
    account_age_days = np.zeros(n, dtype=np.float32)
    cat_diversity = np.zeros(n, dtype=np.float32)
    geo_radius = np.zeros(n, dtype=np.float32)
    geo_dist_last = np.zeros(n, dtype=np.float32)
    geo_speed_kmh = np.zeros(n, dtype=np.float32)
    device_changes = np.zeros(n, dtype=np.float32)
    payment_changes = np.zeros(n, dtype=np.float32)
    is_new_device = np.zeros(n, dtype=np.float32)

    window_sec = recent_window_days * 86400

    user_codes = pd.Categorical(df["user_id"].astype(str)).codes
    order = np.argsort(user_codes, kind="mergesort")
    sorted_codes = user_codes[order]
    breaks = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))

    for s, e in zip(starts, ends, strict=True):
        g_idx = order[s:e]
        g_ts = ts_sec[g_idx]
        if len(g_ts) > 1 and np.any(np.diff(g_ts) < 0):
            sub = np.argsort(g_ts, kind="mergesort")
            g_idx = g_idx[sub]
            g_ts = g_ts[sub]

        first_ts = g_ts[0]
        cum_spend = 0.0
        seen_cats: dict[str, int] = {}
        seen_devices_all: set[str] = set()
        recent_devices: deque[tuple[int, str]] = deque()
        recent_payments: deque[tuple[int, str]] = deque()
        sum_lat = 0.0
        sum_lon = 0.0
        max_dist_centroid = 0.0
        prev_lat: float | None = None
        prev_lon: float | None = None
        prev_t: int | None = None

        for k, row_i in enumerate(g_idx):
            t_cur = int(g_ts[k])
            user_ltv[row_i] = float(cum_spend)
            account_age_days[row_i] = float((t_cur - first_ts) / 86400.0)

            # Causal Shannon entropy of prior merchant categories
            total_prior = k
            if total_prior > 0 and len(seen_cats) > 1:
                inv_total = 1.0 / total_prior
                entropy = 0.0
                for cnt_c in seen_cats.values():
                    p = cnt_c * inv_total
                    entropy -= p * math.log2(p)
                cat_diversity[row_i] = entropy
            elif len(seen_cats) == 1:
                cat_diversity[row_i] = 0.0

            # Trailing window distinct device & payment method counts (prior to t_cur)
            cutoff = t_cur - window_sec
            while recent_devices and recent_devices[0][0] < cutoff:
                recent_devices.popleft()
            while recent_payments and recent_payments[0][0] < cutoff:
                recent_payments.popleft()

            cur_dev = devices[row_i]
            cur_pay = payments[row_i]
            if len(seen_devices_all) > 0 and cur_dev not in seen_devices_all:
                is_new_device[row_i] = 1.0

            distinct_devs = {d for _, d in recent_devices}
            distinct_pays = {p for _, p in recent_payments}
            device_changes[row_i] = float(max(0, len(distinct_devs | {cur_dev}) - 1))
            payment_changes[row_i] = float(max(0, len(distinct_pays | {cur_pay}) - 1))

            # Geo mobility & impossible travel velocity
            cur_lat = float(lats[row_i])
            cur_lon = float(lons[row_i])
            if prev_lat is not None and prev_lon is not None and prev_t is not None:
                centroid_lat = sum_lat / total_prior
                centroid_lon = sum_lon / total_prior
                dist_centroid = haversine_km(centroid_lat, centroid_lon, cur_lat, cur_lon)
                max_dist_centroid = max(max_dist_centroid, dist_centroid)
                geo_radius[row_i] = float(max_dist_centroid)

                step_km = haversine_km(prev_lat, prev_lon, cur_lat, cur_lon)
                geo_dist_last[row_i] = float(step_km)
                dt_hours = max((t_cur - prev_t) / 3600.0, 1e-3)
                geo_speed_kmh[row_i] = float(min(step_km / dt_hours, 20000.0))

            # Update causal state after computing row features
            cum_spend += amounts[row_i]
            c_cur = cats[row_i]
            seen_cats[c_cur] = seen_cats.get(c_cur, 0) + 1
            seen_devices_all.add(cur_dev)
            recent_devices.append((t_cur, cur_dev))
            recent_payments.append((t_cur, cur_pay))
            sum_lat += cur_lat
            sum_lon += cur_lon
            prev_lat, prev_lon, prev_t = cur_lat, cur_lon, t_cur

    return pd.DataFrame(
        {
            "user_lifetime_value": user_ltv,
            "account_age_days": account_age_days,
            "merchant_category_diversity": cat_diversity,
            "geographic_radius": geo_radius,
            "geo_distance_from_last_km": geo_dist_last,
            "geo_speed_kmh": geo_speed_kmh,
            "device_fingerprint_changes": device_changes,
            "payment_method_changes": payment_changes,
            "is_new_device": is_new_device,
        },
        index=df.index,
    )
