"""Dataset loaders and canonical adapters for IEEE-CIS, ULB, PaySim, and Parquet."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.data.validators import (
    validate_canonical_transactions,
    validate_no_future_leakage,
    validate_raw_dataset,
)

DEFAULT_ORIGIN_TS = pd.Timestamp("2024-01-01T00:00:00Z")


def _find_first_existing(base_dir: Path, candidates: list[str]) -> Path:
    for name in candidates:
        path = base_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"None of {candidates} found in {base_dir}. Place raw dataset CSVs in data/raw/."
    )


def load_ieee_cis(
    raw_dir: str | Path = "data/raw/ieee-cis",
    nrows: int | None = None,
    normalize: bool = True,
    origin_ts: pd.Timestamp = DEFAULT_ORIGIN_TS,
) -> pd.DataFrame:
    """Load IEEE-CIS Fraud Detection (transaction + identity tables).

    If normalize=True, maps core columns into the canonical AEGIS transaction schema
    while retaining IEEE-specific columns with an `ieee_` prefix where helpful.
    """
    base = Path(raw_dir)
    txn_path = _find_first_existing(base, ["train_transaction.csv", "ieee_train_transaction.csv"])
    id_path = base / "train_identity.csv"

    txn_df = pd.read_csv(txn_path, nrows=nrows)
    if id_path.exists():
        id_df = pd.read_csv(id_path)
        df = txn_df.merge(id_df, on="TransactionID", how="left")
    else:
        df = txn_df

    validate_raw_dataset(df, "ieee_cis").raise_if_failed()
    if not normalize:
        return df

    ts = origin_ts + pd.to_timedelta(df["TransactionDT"].astype(float), unit="s")
    card_parts = df[["card1", "card2", "card3", "card5"]].fillna("unk").astype(str)
    card_id = "card_" + card_parts.agg("_".join, axis=1)
    user_id = "usr_" + df["card1"].fillna(-1).astype(int).astype(str) + "_" + df["addr1"].fillna(-1).astype(int).astype(str)
    device_raw = df.get("DeviceInfo", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    device_type = df.get("DeviceType", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    email_dom = df.get("P_emaildomain", pd.Series("unknown.com", index=df.index)).fillna("unknown.com").astype(str)

    out = pd.DataFrame(
        {
            "transaction_id": "ieee_" + df["TransactionID"].astype(str),
            "timestamp": ts,
            "user_id": user_id,
            "card_id": card_id,
            "merchant_id": "m_ieee_" + df["ProductCD"].astype(str) + "_" + df["addr2"].fillna(0).astype(int).astype(str),
            "merchant_category": df["ProductCD"].fillna("W").astype(str),
            "device_id": "dev_" + device_type + "_" + device_raw.str.slice(0, 24),
            "ip_address": "10.0." + (df["addr1"].fillna(0).astype(int) % 255).astype(str) + "." + (df["addr2"].fillna(0).astype(int) % 255).astype(str),
            "email_domain": email_dom,
            "amount": df["TransactionAmt"].astype(float).clip(lower=0.0),
            "latitude": 37.0 + ((df["addr1"].fillna(300).astype(float) % 200) - 100) * 0.1,
            "longitude": -95.0 + ((df["addr2"].fillna(87).astype(float) % 200) - 100) * 0.15,
            "payment_method": df.get("card6", pd.Series("debit", index=df.index)).fillna("debit").astype(str),
            "is_card_present": (df["ProductCD"] == "H").astype(int),
            "is_fraud": df["isFraud"].astype(int),
            "source_dataset": "ieee_cis",
        }
    )
    out = out.sort_values("timestamp").reset_index(drop=True)
    validate_canonical_transactions(out).raise_if_failed()
    return out


def load_ulb_credit_card(
    raw_dir: str | Path = "data/raw/ulb",
    nrows: int | None = None,
    normalize: bool = True,
    origin_ts: pd.Timestamp = DEFAULT_ORIGIN_TS,
) -> pd.DataFrame:
    """Load ULB Credit Card Fraud dataset (284,807 txns, 0.17% fraud, V1-V28 PCA)."""
    base = Path(raw_dir)
    csv_path = _find_first_existing(base, ["creditcard.csv", "ulb_creditcard.csv"])
    df = pd.read_csv(csv_path, nrows=nrows)
    validate_raw_dataset(df, "ulb").raise_if_failed()
    if not normalize:
        return df

    ts = origin_ts + pd.to_timedelta(df["Time"].astype(float), unit="s")
    # Derive deterministic entity keys from discretized PCA projections for downstream pipeline parity
    v1_bucket = np.floor(df["V1"].fillna(0.0) * 2).astype(int) % 500
    v2_bucket = np.floor(df["V2"].fillna(0.0) * 2).astype(int) % 100
    out = pd.DataFrame(
        {
            "transaction_id": [f"ulb_{i:07d}" for i in range(len(df))],
            "timestamp": ts,
            "user_id": "usr_ulb_" + v1_bucket.astype(str),
            "card_id": "card_ulb_" + v1_bucket.astype(str),
            "merchant_id": "m_ulb_" + v2_bucket.astype(str),
            "merchant_category": "retail_pca_" + (np.abs(v2_bucket) % 8).astype(str),
            "device_id": "dev_ulb_pos_" + (np.abs(v1_bucket) % 50).astype(str),
            "ip_address": "172.16." + (np.abs(v1_bucket) % 250).astype(str) + "." + (np.abs(v2_bucket) % 250).astype(str),
            "email_domain": "ulb-anonymous.local",
            "amount": df["Amount"].astype(float).clip(lower=0.0),
            "latitude": 50.85 + (df["V3"].fillna(0.0).clip(-5, 5) * 0.2),
            "longitude": 4.35 + (df["V4"].fillna(0.0).clip(-5, 5) * 0.2),
            "payment_method": "credit",
            "is_card_present": 1,
            "is_fraud": df["Class"].astype(int),
            "source_dataset": "ulb",
        }
    )
    # Attach V1..V28 PCA features so ULB benchmarks retain full signal
    for col in [f"V{i}" for i in range(1, 29)]:
        out[col] = df[col].astype(float).values

    out = out.sort_values("timestamp").reset_index(drop=True)
    validate_canonical_transactions(out).raise_if_failed()
    return out


def load_paysim(
    raw_dir: str | Path = "data/raw/paysim",
    nrows: int | None = None,
    normalize: bool = True,
    origin_ts: pd.Timestamp = DEFAULT_ORIGIN_TS,
) -> pd.DataFrame:
    """Load PaySim mobile money laundering synthetic benchmark."""
    base = Path(raw_dir)
    matches = sorted(base.glob("*.csv"))
    if not matches:
        raise FileNotFoundError(f"No PaySim CSV found in {base}")
    df = pd.read_csv(matches[0], nrows=nrows)
    validate_raw_dataset(df, "paysim").raise_if_failed()
    if not normalize:
        return df

    ts = origin_ts + pd.to_timedelta(df["step"].astype(float), unit="h")
    out = pd.DataFrame(
        {
            "transaction_id": [f"ps_{i:08d}" for i in range(len(df))],
            "timestamp": ts,
            "user_id": df["nameOrig"].astype(str),
            "card_id": "wallet_" + df["nameOrig"].astype(str),
            "merchant_id": df["nameDest"].astype(str),
            "merchant_category": df["type"].astype(str),
            "device_id": "mob_" + df["nameOrig"].astype(str).str.slice(0, 8),
            "ip_address": "100.64.0." + (df["step"].astype(int) % 250).astype(str),
            "email_domain": "mobilemoney.local",
            "amount": df["amount"].astype(float).clip(lower=0.0),
            "latitude": 0.0,
            "longitude": 0.0,
            "payment_method": df["type"].astype(str).str.lower(),
            "is_card_present": 0,
            "is_fraud": df["isFraud"].astype(int),
            "source_dataset": "paysim",
        }
    )
    out = out.sort_values("timestamp").reset_index(drop=True)
    validate_canonical_transactions(out).raise_if_failed()
    return out


def load_dataset(
    name: Literal["ieee_cis", "ulb", "paysim", "synthetic"],
    path: str | Path,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Unified loader dispatch for raw benchmarks or pre-generated Parquet."""
    if name == "ieee_cis":
        return load_ieee_cis(path, nrows=nrows)
    if name == "ulb":
        return load_ulb_credit_card(path, nrows=nrows)
    if name == "paysim":
        return load_paysim(path, nrows=nrows)
    if name == "synthetic":
        df = pd.read_parquet(path)
        if nrows is not None:
            df = df.head(nrows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
        validate_canonical_transactions(df).raise_if_failed()
        return df
    raise ValueError(f"Unsupported dataset '{name}'")


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_end: str | pd.Timestamp,
    val_end: str | pd.Timestamp,
    timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe strictly chronologically into train, val, and test partitions."""
    ordered = df.copy()
    ordered[timestamp_col] = pd.to_datetime(ordered[timestamp_col], utc=True)
    ordered = ordered.sort_values(timestamp_col).reset_index(drop=True)

    t_end = pd.Timestamp(train_end)
    v_end = pd.Timestamp(val_end)
    if t_end.tzinfo is None:
        t_end = t_end.tz_localize("UTC")
    if v_end.tzinfo is None:
        v_end = v_end.tz_localize("UTC")

    train_df = ordered[ordered[timestamp_col] <= t_end].copy()
    val_df = ordered[(ordered[timestamp_col] > t_end) & (ordered[timestamp_col] <= v_end)].copy()
    test_df = ordered[ordered[timestamp_col] > v_end].copy()

    validate_no_future_leakage(train_df, val_df, test_df, timestamp_col=timestamp_col)
    return train_df, val_df, test_df
