"""Schema, integrity, and temporal-leakage validators for AEGIS datasets."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CANONICAL_REQUIRED_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "timestamp",
    "user_id",
    "card_id",
    "merchant_id",
    "merchant_category",
    "device_id",
    "ip_address",
    "email_domain",
    "amount",
    "latitude",
    "longitude",
    "payment_method",
    "is_card_present",
    "is_fraud",
)

RAW_DATASET_SIGNATURES: dict[str, set[str]] = {
    "ieee_cis": {"TransactionID", "isFraud", "TransactionDT", "TransactionAmt"},
    "ulb": {"Time", "Amount", "Class", "V1", "V28"},
    "paysim": {"step", "type", "amount", "nameOrig", "nameDest", "isFraud"},
}


@dataclass
class ValidationReport:
    """Structured result from dataset validation checks."""

    dataset_name: str
    passed: bool
    row_count: int
    fraud_count: int
    fraud_rate: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_if_failed(self) -> None:
        if not self.passed:
            joined = "; ".join(self.errors)
            raise ValueError(f"Validation failed for '{self.dataset_name}': {joined}")


def validate_raw_dataset(df: pd.DataFrame, dataset_name: str) -> ValidationReport:
    """Validate that a raw benchmark dataframe matches expected source columns."""
    if dataset_name not in RAW_DATASET_SIGNATURES:
        raise ValueError(f"Unknown raw dataset '{dataset_name}'. Expected one of {list(RAW_DATASET_SIGNATURES)}")

    errors: list[str] = []
    warnings: list[str] = []
    required = RAW_DATASET_SIGNATURES[dataset_name]
    missing = sorted(required - set(df.columns))
    if missing:
        errors.append(f"Missing required columns: {missing}")

    if df.empty:
        errors.append("DataFrame is empty")

    target_col = "Class" if dataset_name == "ulb" else "isFraud"
    fraud_count = int(df[target_col].sum()) if target_col in df.columns else 0
    fraud_rate = float(fraud_count / len(df)) if len(df) > 0 and target_col in df.columns else 0.0

    if target_col in df.columns and fraud_count == 0:
        warnings.append("Zero fraud labels observed in dataset")

    return ValidationReport(
        dataset_name=dataset_name,
        passed=len(errors) == 0,
        row_count=len(df),
        fraud_count=fraud_count,
        fraud_rate=fraud_rate,
        errors=errors,
        warnings=warnings,
    )


def validate_temporal_order(df: pd.DataFrame, timestamp_col: str = "timestamp") -> bool:
    """Check that timestamps exist, contain no nulls, and are monotonically non-decreasing."""
    if timestamp_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{timestamp_col}'")
    ts = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    if ts.isna().any():
        return False
    return bool(ts.is_monotonic_increasing)


def validate_no_future_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    timestamp_col: str = "timestamp",
) -> None:
    """Enforce strict chronological boundaries across train/val/test splits."""
    train_max = pd.to_datetime(train_df[timestamp_col], utc=True).max()
    val_min = pd.to_datetime(val_df[timestamp_col], utc=True).min()
    val_max = pd.to_datetime(val_df[timestamp_col], utc=True).max()

    if train_max >= val_min:
        raise ValueError(
            f"Temporal leakage detected: train_max ({train_max}) >= val_min ({val_min})"
        )

    if test_df is not None and not test_df.empty:
        test_min = pd.to_datetime(test_df[timestamp_col], utc=True).min()
        if val_max >= test_min:
            raise ValueError(
                f"Temporal leakage detected: val_max ({val_max}) >= test_min ({test_min})"
            )


def validate_canonical_transactions(
    df: pd.DataFrame,
    required_columns: Iterable[str] = CANONICAL_REQUIRED_COLUMNS,
    check_sorted: bool = True,
) -> ValidationReport:
    """Validate normalized AEGIS transaction dataframe schema, bounds, and integrity."""
    errors: list[str] = []
    warnings: list[str] = []

    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        errors.append(f"Missing canonical columns: {missing}")

    if df.empty:
        errors.append("Canonical DataFrame is empty")
        return ValidationReport(
            dataset_name="canonical",
            passed=False,
            row_count=0,
            fraud_count=0,
            fraud_rate=0.0,
            errors=errors,
            warnings=warnings,
        )

    if "transaction_id" in df.columns:
        if df["transaction_id"].isna().any():
            errors.append("transaction_id contains nulls")
        elif df["transaction_id"].duplicated().any():
            dup_count = int(df["transaction_id"].duplicated().sum())
            errors.append(f"transaction_id contains {dup_count} duplicate IDs")

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if ts.isna().any():
            errors.append("timestamp contains unparseable or null values")
        elif check_sorted and not ts.is_monotonic_increasing:
            errors.append("timestamp is not sorted in monotonically non-decreasing order")

    if "amount" in df.columns:
        amt = pd.to_numeric(df["amount"], errors="coerce")
        if amt.isna().any():
            errors.append("amount contains null or non-numeric values")
        elif (amt < 0).any():
            errors.append("amount contains negative values")

    if "latitude" in df.columns:
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        if ((lat < -90) | (lat > 90)).any():
            errors.append("latitude outside [-90, 90]")

    if "longitude" in df.columns:
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        if ((lon < -180) | (lon > 180)).any():
            errors.append("longitude outside [-180, 180]")

    if "is_fraud" in df.columns:
        unique_labels = set(pd.Series(df["is_fraud"]).dropna().unique().tolist())
        if not unique_labels.issubset({0, 1}):
            errors.append(f"is_fraud must be binary {{0,1}}, got {sorted(unique_labels)}")
        fraud_count = int(np.sum(df["is_fraud"].astype(int)))
    else:
        fraud_count = 0

    fraud_rate = float(fraud_count / len(df)) if len(df) > 0 else 0.0
    if fraud_rate == 0.0:
        warnings.append("Dataset contains 0% fraud; verify label mapping")
    elif fraud_rate > 0.25:
        warnings.append(f"Unusually high fraud rate ({fraud_rate:.2%}) for financial transactions")

    return ValidationReport(
        dataset_name="canonical",
        passed=len(errors) == 0,
        row_count=len(df),
        fraud_count=fraud_count,
        fraud_rate=fraud_rate,
        errors=errors,
        warnings=warnings,
    )
