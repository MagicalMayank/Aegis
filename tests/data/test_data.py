"""Unit tests for data validators, loaders, and synthetic drift generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.generators import DriftType, SyntheticConfig, SyntheticFraudGenerator
from src.data.loaders import (
    load_ieee_cis,
    load_paysim,
    load_ulb_credit_card,
    temporal_train_val_test_split,
)
from src.data.validators import (
    validate_canonical_transactions,
    validate_no_future_leakage,
    validate_temporal_order,
)


@pytest.mark.unit
@pytest.mark.parametrize("drift_type", list(DriftType))
def test_synthetic_generator_all_drift_regimes(drift_type: DriftType) -> None:
    cfg = SyntheticConfig(
        n_users=120,
        n_merchants=30,
        n_days=14,
        txns_per_day=120,
        fraud_rate=0.02,
        drift_type=drift_type,
        drift_magnitude=0.7,
        drift_start_day=7,
        drift_duration_days=5,
        seed=123,
    )
    df = SyntheticFraudGenerator(cfg).generate()

    report = validate_canonical_transactions(df)
    assert report.passed, f"Validation errors for {drift_type}: {report.errors}"
    assert validate_temporal_order(df)
    assert 0.01 <= report.fraud_rate <= 0.04
    assert set(df["drift_regime"].unique()) == {drift_type.value}


@pytest.mark.unit
def test_synthetic_generator_fraud_rate_bounds() -> None:
    with pytest.raises(ValueError):
        SyntheticConfig(fraud_rate=0.0001)
    with pytest.raises(ValueError):
        SyntheticConfig(fraud_rate=0.10)


@pytest.mark.unit
def test_temporal_split_prevents_future_leakage() -> None:
    cfg = SyntheticConfig(n_users=60, n_merchants=15, n_days=12, txns_per_day=100, seed=7)
    df = SyntheticFraudGenerator(cfg).generate()

    train_df, val_df, test_df = temporal_train_val_test_split(
        df,
        train_end="2024-01-06T23:59:59Z",
        val_end="2024-01-09T23:59:59Z",
    )
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    validate_no_future_leakage(train_df, val_df, test_df)

    # Deliberately introduce overlap to assert leakage raises
    bad_val = pd.concat([train_df.tail(1), val_df], ignore_index=True)
    with pytest.raises(ValueError, match="Temporal leakage"):
        validate_no_future_leakage(train_df, bad_val, test_df)


@pytest.mark.unit
def test_ieee_cis_loader_adapter(tmp_path) -> None:
    txn = pd.DataFrame(
        {
            "TransactionID": [1001, 1002, 1003],
            "isFraud": [0, 1, 0],
            "TransactionDT": [86400, 90000, 95000],
            "TransactionAmt": [42.5, 999.0, 18.0],
            "ProductCD": ["W", "C", "H"],
            "card1": [1000, 2000, 1000],
            "card2": [100, 200, 100],
            "card3": [150, 150, 150],
            "card5": [226, 226, 226],
            "card6": ["debit", "credit", "debit"],
            "addr1": [315, 204, 315],
            "addr2": [87, 87, 87],
            "P_emaildomain": ["gmail.com", "proton.me", "gmail.com"],
        }
    )
    ident = pd.DataFrame(
        {
            "TransactionID": [1001, 1002],
            "DeviceType": ["desktop", "mobile"],
            "DeviceInfo": ["Windows", "iOS"],
        }
    )
    txn.to_csv(tmp_path / "train_transaction.csv", index=False)
    ident.to_csv(tmp_path / "train_identity.csv", index=False)

    df = load_ieee_cis(tmp_path, normalize=True)
    assert len(df) == 3
    assert validate_canonical_transactions(df).passed
    assert df["is_fraud"].sum() == 1


@pytest.mark.unit
def test_ulb_and_paysim_loader_adapters(tmp_path) -> None:
    ulb_dir = tmp_path / "ulb"
    ulb_dir.mkdir()
    ulb_data = {"Time": [0.0, 120.0], "Amount": [12.3, 450.0], "Class": [0, 1]}
    for i in range(1, 29):
        ulb_data[f"V{i}"] = [0.1 * i, -0.2 * i]
    pd.DataFrame(ulb_data).to_csv(ulb_dir / "creditcard.csv", index=False)

    ulb_df = load_ulb_credit_card(ulb_dir, normalize=True)
    assert validate_canonical_transactions(ulb_df).passed
    assert "V28" in ulb_df.columns

    ps_dir = tmp_path / "paysim"
    ps_dir.mkdir()
    pd.DataFrame(
        {
            "step": [1, 2],
            "type": ["PAYMENT", "TRANSFER"],
            "amount": [50.0, 5000.0],
            "nameOrig": ["C100", "C200"],
            "nameDest": ["M100", "C300"],
            "isFraud": [0, 1],
        }
    ).to_csv(ps_dir / "paysim.csv", index=False)

    ps_df = load_paysim(ps_dir, normalize=True)
    assert validate_canonical_transactions(ps_df).passed
    assert int(ps_df["is_fraud"].sum()) == 1


@pytest.mark.unit
def test_adversarial_scorer_reduces_post_drift_scores() -> None:
    def naive_amount_scorer(frame: pd.DataFrame) -> np.ndarray:
        return (frame["amount"].to_numpy() / 500.0).clip(0.0, 1.0)

    cfg = SyntheticConfig(
        n_users=50,
        n_merchants=10,
        n_days=10,
        txns_per_day=100,
        fraud_rate=0.03,
        drift_type=DriftType.ADVERSARIAL,
        drift_start_day=5,
        adversarial_scorer=naive_amount_scorer,
        seed=99,
    )
    df = SyntheticFraudGenerator(cfg).generate()
    post_drift_fraud = df[(df["is_fraud"] == 1) & (df["timestamp"] >= pd.Timestamp("2024-01-06T00:00:00Z"))]
    assert len(post_drift_fraud) > 0
    assert (post_drift_fraud["amount"] <= 495.0).all()
