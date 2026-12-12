"""Dual offline (versioned Parquet) and online (Redis with TTL) FeatureStore."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

try:
    import redis
except ImportError:  # pragma: no cover
    redis = None  # type: ignore[assignment]


class _InMemoryTTLStore:
    """Lightweight Redis-compatible TTL fallback for sandboxed tests and local dev."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float | None]] = {}

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        exp = (time.time() + ex) if ex is not None else None
        self._data[key] = (value, exp)

    def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        val, exp = item
        if exp is not None and time.time() > exp:
            self._data.pop(key, None)
            return None
        return val

    def mget(self, keys: list[str]) -> list[str | None]:
        return [self.get(k) for k in keys]

    def ping(self) -> bool:
        return True


class FeatureStore:
    """Unified offline (versioned Parquet) and online (Redis) feature store."""

    def __init__(
        self,
        offline_base_path: str | Path = "data/processed/features",
        version: str = "v1.0.0",
        redis_url: str = "redis://localhost:6379/0",
        key_prefix: str = "aegis:fs:v1",
        default_ttl: int = 86400 * 30,
        use_memory_fallback: bool = True,
    ) -> None:
        self.offline_base_path = Path(offline_base_path)
        self.version = version
        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self.default_ttl = default_ttl
        self.use_memory_fallback = use_memory_fallback
        self._online_client = self._connect_online()

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/feature_config.yaml",
        use_memory_fallback: bool = True,
    ) -> FeatureStore:
        """Instantiate FeatureStore from `configs/feature_config.yaml`."""
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["feature_store"]
        off = cfg["offline"]
        onl = cfg["online"]
        return cls(
            offline_base_path=off["base_path"],
            version=off["version"],
            redis_url=onl["redis_url"],
            key_prefix=onl["key_prefix"],
            default_ttl=int(onl["ttl_seconds"].get("user_velocity", 2592000)),
            use_memory_fallback=use_memory_fallback,
        )

    def _connect_online(self) -> Any:
        if redis is not None:
            try:
                client = redis.Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                )
                client.ping()
                return client
            except Exception:
                if not self.use_memory_fallback:
                    raise
        return _InMemoryTTLStore()

    @property
    def is_redis_connected(self) -> bool:
        return not isinstance(self._online_client, _InMemoryTTLStore)

    def _format_key(self, entity_key: str) -> str:
        if entity_key.startswith(self.key_prefix):
            return entity_key
        return f"{self.key_prefix}:{entity_key}"

    def compute_and_store(
        self,
        features: dict[str, Any],
        entity_key: str,
        ttl: int | None = None,
    ) -> None:
        """Serialize and store computed entity features in the online store with TTL."""
        key = self._format_key(entity_key)
        payload = json.dumps(features, default=float)
        effective_ttl = self.default_ttl if ttl is None else int(ttl)
        self._online_client.set(key, payload, ex=effective_ttl)

    def get_online_features(
        self,
        user_id: str,
        merchant_id: str,
        card_id: str | None = None,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Fetch and merge online features for user, merchant, and optional card/device."""
        entity_keys = [f"user:{user_id}", f"merchant:{merchant_id}"]
        if card_id:
            entity_keys.append(f"card:{card_id}")
        if device_id:
            entity_keys.append(f"device:{device_id}")

        redis_keys = [self._format_key(ek) for ek in entity_keys]
        raw_values = self._online_client.mget(redis_keys)

        merged: dict[str, Any] = {}
        for raw in raw_values:
            if raw:
                merged.update(json.loads(raw))
        return merged

    def _version_dir(self, version: str | None = None) -> Path:
        return self.offline_base_path / (version or self.version)

    def save_offline_features(
        self,
        df: pd.DataFrame,
        version: str | None = None,
        filename: str = "features.parquet",
    ) -> Path:
        """Persist versioned offline training/evaluation features to Parquet."""
        if "timestamp" not in df.columns:
            raise ValueError("Offline feature DataFrame must include 'timestamp' column")

        out_dir = self._version_dir(version)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

        work = df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        work = work.sort_values("timestamp").reset_index(drop=True)
        work.to_parquet(out_path, index=False)
        return out_path

    def get_offline_features(
        self,
        date_range: tuple[str | pd.Timestamp, str | pd.Timestamp] | None = None,
        version: str | None = None,
        filename: str = "features.parquet",
    ) -> pd.DataFrame:
        """Load versioned offline features optionally filtered by UTC date_range."""
        path = self._version_dir(version) / filename
        if not path.exists():
            raise FileNotFoundError(f"Offline feature artifact not found at {path}")

        df = pd.read_parquet(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if date_range is not None:
            start_ts = pd.Timestamp(date_range[0])
            end_ts = pd.Timestamp(date_range[1])
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
            df = df.loc[mask].reset_index(drop=True)
        return df

    def sync_latest_entities_to_online(
        self,
        raw_df: pd.DataFrame,
        feature_df: pd.DataFrame,
        ttl: int | None = None,
    ) -> int:
        """Populate online store with the latest observed state per user and merchant."""
        combined = pd.concat(
            [
                raw_df[["user_id", "merchant_id", "card_id", "device_id", "timestamp"]].reset_index(drop=True),
                feature_df.reset_index(drop=True),
            ],
            axis=1,
        ).sort_values("timestamp")

        stored = 0
        user_cols = [c for c in feature_df.columns if c.startswith(("user_", "amount_", "time_since", "hour_", "day_", "account_", "merchant_category_div", "geographic_", "geo_", "device_fingerprint", "payment_method", "is_new_"))]
        merchant_cols = [c for c in feature_df.columns if c.startswith("merchant_")]

        for uid, row in combined.groupby("user_id").tail(1).set_index("user_id").iterrows():
            payload = {c: float(row[c]) for c in user_cols if pd.notna(row[c])}
            self.compute_and_store(payload, f"user:{uid}", ttl=ttl)
            stored += 1

        for mid, row in combined.groupby("merchant_id").tail(1).set_index("merchant_id").iterrows():
            payload = {c: float(row[c]) for c in merchant_cols if pd.notna(row[c])}
            self.compute_and_store(payload, f"merchant:{mid}", ttl=ttl)
            stored += 1

        return stored
