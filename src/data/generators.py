"""Realistic synthetic financial transaction & concept-drift generator for AEGIS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from src.data.validators import validate_canonical_transactions

MERCHANT_CATEGORIES: tuple[str, ...] = (
    "grocery",
    "dining",
    "gas_station",
    "ecommerce_retail",
    "electronics",
    "travel",
    "digital_goods",
    "money_transfer",
)

CATEGORY_AMOUNT_MULTIPLIER: dict[str, float] = {
    "grocery": 0.85,
    "dining": 0.65,
    "gas_station": 0.70,
    "ecommerce_retail": 1.15,
    "electronics": 2.40,
    "travel": 3.20,
    "digital_goods": 0.90,
    "money_transfer": 2.10,
}

CATEGORY_CNP_PROB: dict[str, float] = {
    "grocery": 0.12,
    "dining": 0.15,
    "gas_station": 0.05,
    "ecommerce_retail": 0.96,
    "electronics": 0.72,
    "travel": 0.88,
    "digital_goods": 0.99,
    "money_transfer": 0.98,
}

EMAIL_DOMAINS: tuple[str, ...] = (
    "gmail.com",
    "outlook.com",
    "yahoo.com",
    "icloud.com",
    "proton.me",
    "fastmail.com",
    "tempmail.org",
)

US_CITY_HUBS: tuple[tuple[float, float], ...] = (
    (40.7128, -74.0060),   # NYC
    (34.0522, -118.2437),  # LA
    (41.8781, -87.6298),   # Chicago
    (29.7604, -95.3698),   # Houston
    (37.7749, -122.4194),  # SF
    (47.6062, -122.3321),  # Seattle
    (33.7490, -84.3880),   # Atlanta
    (25.7617, -80.1918),   # Miami
)


class DriftType(str, Enum):
    """Supported synthetic concept and data drift regimes."""

    NONE = "none"
    GRADUAL = "gradual"
    SUDDEN = "sudden"
    INCREMENTAL = "incremental"
    RECURRING = "recurring"
    ADVERSARIAL = "adversarial"
    COVARIATE = "covariate"


@dataclass
class SyntheticConfig:
    """Configuration for synthetic transaction stream generation."""

    n_users: int = 2000
    n_merchants: int = 250
    n_days: int = 90
    txns_per_day: int = 1000
    fraud_rate: float = 0.015  # 0.001 to 0.05
    start_date: str = "2024-01-01T00:00:00Z"
    drift_type: DriftType = DriftType.NONE
    drift_magnitude: float = 0.5  # [0.0, 1.0]
    drift_start_day: int = 45
    drift_duration_days: int = 30
    incremental_step_days: int = 15
    seed: int = 42
    adversarial_scorer: Callable[[pd.DataFrame], np.ndarray] | None = field(
        default=None, repr=False
    )

    def __post_init__(self) -> None:
        if not (0.001 <= self.fraud_rate <= 0.05):
            raise ValueError(f"fraud_rate must be in [0.001, 0.05], got {self.fraud_rate}")
        if not (0.0 <= self.drift_magnitude <= 1.0):
            raise ValueError(f"drift_magnitude must be in [0.0, 1.0], got {self.drift_magnitude}")


class SyntheticFraudGenerator:
    """Generates temporally consistent financial transactions with configurable drift."""

    def __init__(self, config: SyntheticConfig | None = None) -> None:
        self.config = config or SyntheticConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self._init_entities()

    def _init_entities(self) -> None:
        n_u = self.config.n_users
        n_m = self.config.n_merchants

        hub_idx = self.rng.integers(0, len(US_CITY_HUBS), size=n_u)
        hubs = np.array([US_CITY_HUBS[i] for i in hub_idx])

        self.users = pd.DataFrame(
            {
                "user_id": [f"usr_{i:05d}" for i in range(n_u)],
                "card_id": [f"card_{i:05d}_0" for i in range(n_u)],
                "device_id": [f"dev_{i:05d}_0" for i in range(n_u)],
                "ip_address": [f"192.168.{i // 250}.{(i % 250) + 1}" for i in range(n_u)],
                "email_domain": self.rng.choice(
                    EMAIL_DOMAINS[:5], size=n_u, p=[0.48, 0.22, 0.14, 0.10, 0.06]
                ),
                "mu_log_amt": self.rng.normal(3.75, 0.55, size=n_u),  # ~$42 median baseline
                "sigma_log_amt": self.rng.uniform(0.35, 0.65, size=n_u),
                "peak_hour": self.rng.integers(9, 21, size=n_u),
                "home_lat": hubs[:, 0] + self.rng.normal(0.0, 0.08, size=n_u),
                "home_lon": hubs[:, 1] + self.rng.normal(0.0, 0.08, size=n_u),
                "account_age_days": self.rng.integers(30, 1800, size=n_u),
                "pref_cat_idx": self.rng.integers(0, len(MERCHANT_CATEGORIES), size=n_u),
            }
        )

        m_hub_idx = self.rng.integers(0, len(US_CITY_HUBS), size=n_m)
        m_hubs = np.array([US_CITY_HUBS[i] for i in m_hub_idx])
        self.merchants = pd.DataFrame(
            {
                "merchant_id": [f"m_{i:04d}" for i in range(n_m)],
                "merchant_category": self.rng.choice(MERCHANT_CATEGORIES, size=n_m),
                "lat": m_hubs[:, 0] + self.rng.normal(0.0, 0.15, size=n_m),
                "lon": m_hubs[:, 1] + self.rng.normal(0.0, 0.15, size=n_m),
                "is_collusive_pool": (self.rng.random(n_m) < 0.04).astype(int),
            }
        )

        # Shared mule / ring devices & cards for fraud ring injection
        self.ring_devices = [f"dev_ring_{i:03d}" for i in range(25)]
        self.ring_cards = [f"card_ring_{i:03d}" for i in range(25)]
        self.ring_ips = [f"45.142.{i // 20}.{(i % 20) + 10}" for i in range(40)]

    def _drift_intensity(self, day_index: float) -> float:
        """Return drift intensity alpha in [0, drift_magnitude] for a given day."""
        cfg = self.config
        if cfg.drift_type == DriftType.NONE:
            return 0.0
        if cfg.drift_type == DriftType.SUDDEN:
            return cfg.drift_magnitude if day_index >= cfg.drift_start_day else 0.0
        if cfg.drift_type == DriftType.GRADUAL:
            if day_index < cfg.drift_start_day:
                return 0.0
            progress = min(1.0, (day_index - cfg.drift_start_day) / max(1, cfg.drift_duration_days))
            return cfg.drift_magnitude * progress
        if cfg.drift_type == DriftType.INCREMENTAL:
            if day_index < cfg.drift_start_day:
                return 0.0
            n_steps = int((day_index - cfg.drift_start_day) // max(1, cfg.incremental_step_days)) + 1
            max_steps = max(1, (cfg.n_days - cfg.drift_start_day) // max(1, cfg.incremental_step_days))
            return cfg.drift_magnitude * min(1.0, n_steps / max_steps)
        if cfg.drift_type == DriftType.RECURRING:
            cycle = 0.5 * (1.0 + np.sin(2.0 * np.pi * day_index / 14.0))
            return float(cfg.drift_magnitude * cycle)
        if cfg.drift_type in (DriftType.ADVERSARIAL, DriftType.COVARIATE):
            if day_index < cfg.drift_start_day:
                return 0.0
            progress = min(1.0, (day_index - cfg.drift_start_day) / max(1, cfg.drift_duration_days))
            return cfg.drift_magnitude * progress
        return 0.0

    def generate(self) -> pd.DataFrame:
        """Generate a complete synthetic transaction DataFrame sorted chronologically."""
        cfg = self.config
        origin = pd.Timestamp(cfg.start_date)
        if origin.tzinfo is None:
            origin = origin.tz_localize("UTC")

        day_frames: list[pd.DataFrame] = []
        txn_counter = 0

        for day in range(cfg.n_days):
            day_ts = origin + pd.Timedelta(days=day)
            dow = day_ts.dayofweek
            dom = day_ts.day
            alpha = self._drift_intensity(float(day))

            # Seasonal, weekend, and payday volume effects
            vol_mult = 1.0 + (0.18 if dow >= 5 else 0.0) + (0.15 if dom in (1, 15, 28, 29, 30, 31) else 0.0)
            vol_mult += 0.10 * np.sin(2.0 * np.pi * day / 30.0)
            n_day_txns = max(50, int(cfg.txns_per_day * vol_mult))

            # Recurring/prior shift can modulate daily fraud rate slightly
            eff_fraud_rate = cfg.fraud_rate
            if cfg.drift_type == DriftType.RECURRING:
                eff_fraud_rate = float(np.clip(cfg.fraud_rate * (0.7 + 1.2 * alpha), 0.001, 0.05))

            n_fraud = max(1, int(round(n_day_txns * eff_fraud_rate)))
            n_legit = n_day_txns - n_fraud

            legit_df = self._generate_legit_day(day, day_ts, n_legit, alpha, txn_counter)
            txn_counter += len(legit_df)

            fraud_df = self._generate_fraud_day(day, day_ts, n_fraud, alpha, txn_counter, legit_df)
            txn_counter += len(fraud_df)

            day_df = pd.concat([legit_df, fraud_df], ignore_index=True)
            day_frames.append(day_df)

        full_df = pd.concat(day_frames, ignore_index=True)
        full_df = full_df.sort_values("timestamp").reset_index(drop=True)
        full_df["transaction_id"] = [f"syn_{i:08d}" for i in range(len(full_df))]

        if cfg.drift_type == DriftType.ADVERSARIAL and cfg.adversarial_scorer is not None:
            full_df = self._apply_adversarial_adaptation(full_df)

        validate_canonical_transactions(full_df).raise_if_failed()
        return full_df

    def _generate_legit_day(
        self,
        day: int,
        day_ts: pd.Timestamp,
        n: int,
        alpha: float,
        start_idx: int,
    ) -> pd.DataFrame:
        u_idx = self.rng.integers(0, len(self.users), size=n)
        u = self.users.iloc[u_idx].reset_index(drop=True)

        # Pick merchant: 60% chance of user's preferred category
        use_pref = self.rng.random(n) < 0.60
        m_idx = self.rng.integers(0, len(self.merchants), size=n)
        m = self.merchants.iloc[m_idx].reset_index(drop=True)

        cats = m["merchant_category"].to_numpy().copy()
        pref_cats = np.array([MERCHANT_CATEGORIES[i] for i in u["pref_cat_idx"].to_numpy()])
        cats = np.where(use_pref, pref_cats, cats)

        # Covariate shift: e-commerce & digital spend surge, shifted active hours
        cnp_boost = 0.25 * alpha if self.config.drift_type == DriftType.COVARIATE else 0.0
        spend_boost = 1.0 + (0.35 * alpha if self.config.drift_type == DriftType.COVARIATE else 0.0)
        if self.config.drift_type == DriftType.COVARIATE and alpha > 0:
            shift_mask = self.rng.random(n) < (0.40 * alpha)
            cats = np.where(shift_mask, "ecommerce_retail", cats)

        # Time of day centered on user's peak hour
        hours = np.clip(np.round(self.rng.normal(u["peak_hour"], 3.2)), 0, 23).astype(int)
        mins = self.rng.integers(0, 60, size=n)
        secs = self.rng.integers(0, 60, size=n)
        timestamps = [
            day_ts + pd.Timedelta(hours=int(h), minutes=int(mi), seconds=int(s))
            for h, mi, s in zip(hours, mins, secs, strict=True)
        ]

        # Amount correlated with user baseline + category multiplier + payday bump
        dom = day_ts.day
        payday_mult = 1.15 if dom in (1, 15, 28, 29, 30, 31) else 1.0
        cat_mult = np.array([CATEGORY_AMOUNT_MULTIPLIER[c] for c in cats])
        raw_amt = np.exp(self.rng.normal(u["mu_log_amt"], u["sigma_log_amt"]))
        amounts = np.round(np.clip(raw_amt * cat_mult * payday_mult * spend_boost, 1.5, 15000.0), 2)

        cnp_probs = np.array([min(0.99, CATEGORY_CNP_PROB[c] + cnp_boost) for c in cats])
        is_cp = (self.rng.random(n) >= cnp_probs).astype(int)

        lat = np.where(is_cp == 1, m["lat"], u["home_lat"] + self.rng.normal(0.0, 0.05, size=n))
        lon = np.where(is_cp == 1, m["lon"], u["home_lon"] + self.rng.normal(0.0, 0.05, size=n))

        return pd.DataFrame(
            {
                "transaction_id": [f"tmp_{start_idx + i}" for i in range(n)],
                "timestamp": timestamps,
                "user_id": u["user_id"].to_numpy(),
                "card_id": u["card_id"].to_numpy(),
                "merchant_id": m["merchant_id"].to_numpy(),
                "merchant_category": cats,
                "device_id": u["device_id"].to_numpy(),
                "ip_address": u["ip_address"].to_numpy(),
                "email_domain": u["email_domain"].to_numpy(),
                "amount": amounts,
                "latitude": np.clip(lat, -89.9, 89.9),
                "longitude": np.clip(lon, -179.9, 179.9),
                "payment_method": np.where(is_cp == 1, "chip_pin", "card_online"),
                "is_card_present": is_cp,
                "is_fraud": np.zeros(n, dtype=int),
                "fraud_type": ["legitimate"] * n,
                "drift_regime": [self.config.drift_type.value] * n,
            }
        )

    def _generate_fraud_day(
        self,
        day: int,
        day_ts: pd.Timestamp,
        n: int,
        alpha: float,
        start_idx: int,
        legit_df: pd.DataFrame,
    ) -> pd.DataFrame:
        u_idx = self.rng.integers(0, len(self.users), size=n)
        u = self.users.iloc[u_idx].reset_index(drop=True)
        m_idx = self.rng.integers(0, len(self.merchants), size=n)
        m = self.merchants.iloc[m_idx].reset_index(drop=True)

        # Shift fraud typology mix as drift intensity alpha rises
        base_probs = np.array([0.22, 0.25, 0.18, 0.15, 0.20])
        shifted_probs = np.array([0.12, 0.14, 0.14, 0.28, 0.32])
        mix = (1.0 - alpha) * base_probs + alpha * shifted_probs
        mix = mix / mix.sum()
        typologies = self.rng.choice(
            ["velocity_attack", "amount_anomaly", "geo_impossibility", "merchant_collusion", "ato"],
            size=n,
            p=mix,
        )

        amounts = np.exp(u["mu_log_amt"].to_numpy()) * self.rng.uniform(3.0, 10.0, size=n)
        hours = self.rng.choice([1, 2, 3, 4, 22, 23], size=n)
        mins = self.rng.integers(0, 60, size=n)
        secs = self.rng.integers(0, 60, size=n)
        devices = u["device_id"].to_numpy().copy()
        cards = u["card_id"].to_numpy().copy()
        ips = u["ip_address"].to_numpy().copy()
        emails = u["email_domain"].to_numpy().copy()
        cats = m["merchant_category"].to_numpy().copy()
        merchants = m["merchant_id"].to_numpy().copy()
        lat = u["home_lat"].to_numpy().copy()
        lon = u["home_lon"].to_numpy().copy()
        is_cp = np.zeros(n, dtype=int)

        collusive_merchants = self.merchants[self.merchants["is_collusive_pool"] == 1]["merchant_id"].to_numpy()
        if len(collusive_merchants) == 0:
            collusive_merchants = self.merchants["merchant_id"].head(5).to_numpy()

        for i, ftype in enumerate(typologies):
            if ftype == "velocity_attack":
                # Cluster burst around same hour/minute & shared card
                anchor_hour = int(hours[i])
                hours[i] = anchor_hour
                mins[i] = int(i % 15)
                amounts[i] = round(float(self.rng.uniform(45.0, 260.0)), 2)
                cats[i] = "digital_goods"
                devices[i] = self.ring_devices[i % 5]
            elif ftype == "amount_anomaly":
                amounts[i] = round(float(np.exp(u["mu_log_amt"].iloc[i]) * self.rng.uniform(6.0, 16.0)), 2)
                cats[i] = self.rng.choice(["electronics", "travel", "money_transfer"])
                emails[i] = self.rng.choice(["proton.me", "tempmail.org"])
            elif ftype == "geo_impossibility":
                # Distant jump across continents / coasts
                lat[i] = float(np.clip(lat[i] + self.rng.choice([-25.0, 25.0]), -85.0, 85.0))
                lon[i] = float(np.clip(lon[i] + self.rng.choice([-70.0, 70.0]), -175.0, 175.0))
                ips[i] = self.ring_ips[i % len(self.ring_ips)]
                amounts[i] = round(float(self.rng.uniform(180.0, 1400.0)), 2)
            elif ftype == "merchant_collusion":
                merchants[i] = str(collusive_merchants[i % len(collusive_merchants)])
                devices[i] = self.ring_devices[i % len(self.ring_devices)]
                cards[i] = self.ring_cards[i % len(self.ring_cards)]
                ips[i] = self.ring_ips[i % len(self.ring_ips)]
                cats[i] = "money_transfer"
                amounts[i] = round(float(self.rng.uniform(300.0, 2400.0)), 2)
            elif ftype == "ato":
                devices[i] = f"dev_ato_{day}_{i}"
                ips[i] = self.ring_ips[i % len(self.ring_ips)]
                emails[i] = "tempmail.org"
                cats[i] = self.rng.choice(["electronics", "digital_goods", "money_transfer"])
                amounts[i] = round(float(np.exp(u["mu_log_amt"].iloc[i]) * self.rng.uniform(4.0, 9.0)), 2)

        # Drift-specific adaptations to fraud patterns
        if self.config.drift_type == DriftType.GRADUAL and alpha > 0:
            # Gradual escalation or stealth shift
            amounts = amounts * (1.0 - 0.35 * alpha) + (490.0 * alpha)
        elif self.config.drift_type == DriftType.SUDDEN and alpha > 0:
            # New unseen ring signatures & daytime shift
            hours = np.where(self.rng.random(n) < alpha, self.rng.integers(10, 19, size=n), hours)
            devices = np.array([f"dev_newring_{d % 12}" if alpha > 0 else dev for d, dev in enumerate(devices)])
            cats = np.where(self.rng.random(n) < alpha, "ecommerce_retail", cats)
        elif self.config.drift_type == DriftType.ADVERSARIAL and alpha > 0:
            # Adversarial evasion: mimic user active hours and stay under naive dollar thresholds
            hours = np.where(self.rng.random(n) < alpha, u["peak_hour"].to_numpy(), hours)
            amounts = np.minimum(amounts, 485.0 * (1.0 - 0.2 * alpha) + 120.0)
            emails = np.where(self.rng.random(n) < alpha, "gmail.com", emails)

        timestamps = [
            day_ts + pd.Timedelta(hours=int(h), minutes=int(mi), seconds=int(s))
            for h, mi, s in zip(hours, mins, secs, strict=True)
        ]

        return pd.DataFrame(
            {
                "transaction_id": [f"tmp_{start_idx + i}" for i in range(n)],
                "timestamp": timestamps,
                "user_id": u["user_id"].to_numpy(),
                "card_id": cards,
                "merchant_id": merchants,
                "merchant_category": cats,
                "device_id": devices,
                "ip_address": ips,
                "email_domain": emails,
                "amount": np.round(np.clip(amounts, 5.0, 25000.0), 2),
                "latitude": np.clip(lat, -89.9, 89.9),
                "longitude": np.clip(lon, -179.9, 179.9),
                "payment_method": ["card_online"] * n,
                "is_card_present": is_cp,
                "is_fraud": np.ones(n, dtype=int),
                "fraud_type": typologies,
                "drift_regime": [self.config.drift_type.value] * n,
            }
        )

    def _apply_adversarial_adaptation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Iteratively perturb post-drift fraud amounts toward lower model detection scores."""
        scorer = self.config.adversarial_scorer
        if scorer is None:
            return df
        origin = pd.Timestamp(self.config.start_date)
        if origin.tzinfo is None:
            origin = origin.tz_localize("UTC")
        drift_ts = origin + pd.Timedelta(days=self.config.drift_start_day)
        mask = (df["is_fraud"] == 1) & (pd.to_datetime(df["timestamp"], utc=True) >= drift_ts)
        if not mask.any():
            return df

        best = df.loc[mask].copy()
        best_scores = scorer(best)
        for scale in (0.75, 0.50, 0.35):
            cand = df.loc[mask].copy()
            cand["amount"] = np.round(np.clip(cand["amount"] * scale, 15.0, 495.0), 2)
            cand_scores = scorer(cand)
            improved = cand_scores < best_scores
            best.loc[improved, "amount"] = cand.loc[improved, "amount"]
            best_scores = np.where(improved, cand_scores, best_scores)

        out = df.copy()
        out.loc[mask, "amount"] = best["amount"]
        return out
