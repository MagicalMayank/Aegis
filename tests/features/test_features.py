"""Unit tests for velocity, behavioral, graph, aggregation, and FeatureStore."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.generators import SyntheticConfig, SyntheticFraudGenerator
from src.features.aggregation import EntityRiskAggregator
from src.features.behavioral import compute_behavioral_features, haversine_km
from src.features.graph import EntityGraphBuilder
from src.features.pipeline import FeaturePipeline
from src.features.store import FeatureStore
from src.features.velocity import compute_velocity_features


def _sample_transactions() -> pd.DataFrame:
    base = pd.Timestamp("2024-03-01T10:00:00Z")
    return pd.DataFrame(
        {
            "transaction_id": ["t1", "t2", "t3", "t4"],
            "timestamp": [
                base,
                base + pd.Timedelta(minutes=30),
                base + pd.Timedelta(hours=3),
                base + pd.Timedelta(days=10),
            ],
            "user_id": ["u1", "u1", "u1", "u1"],
            "card_id": ["c1", "c1", "c1", "c1"],
            "merchant_id": ["m1", "m2", "m1", "m3"],
            "merchant_category": ["grocery", "dining", "grocery", "electronics"],
            "device_id": ["d1", "d1", "d2", "d2"],
            "ip_address": ["1.1.1.1", "1.1.1.1", "9.9.9.9", "9.9.9.9"],
            "email_domain": ["gmail.com", "gmail.com", "gmail.com", "gmail.com"],
            "amount": [50.0, 100.0, 150.0, 1200.0],
            "latitude": [40.7128, 40.7128, 51.5074, 51.5074],  # NYC -> London on t3!
            "longitude": [-74.0060, -74.0060, -0.1278, -0.1278],
            "payment_method": ["chip_pin", "chip_pin", "card_online", "card_online"],
            "is_card_present": [1, 1, 0, 0],
            "is_fraud": [0, 0, 1, 0],
        }
    )


@pytest.mark.unit
def test_velocity_features_strictly_causal() -> None:
    df = _sample_transactions()
    vel = compute_velocity_features(df)

    # Row 0 has no prior history
    assert vel.loc[0, "user_txn_count_1h"] == 0.0
    assert vel.loc[0, "merchant_repeat_indicator"] == 0.0

    # Row 1 (30 min later) sees 1 txn in 1h, avg=50
    assert vel.loc[1, "user_txn_count_1h"] == 1.0
    assert vel.loc[1, "time_since_last_txn"] == pytest.approx(1800.0)
    assert vel.loc[1, "amount_avg_last_7d"] == pytest.approx(50.0)

    # Row 2 (3h after t1, 2.5h after t2) has 0 txns in 1h, 2 txns in 6h, repeat merchant m1=1
    assert vel.loc[2, "user_txn_count_1h"] == 0.0
    assert vel.loc[2, "user_txn_count_6h"] == 2.0
    assert vel.loc[2, "merchant_repeat_indicator"] == 1.0

    # Mutate future row t4 amount wildly -> earlier rows must be 100% invariant
    df_mut = df.copy()
    df_mut.loc[3, "amount"] = 999999.0
    vel_mut = compute_velocity_features(df_mut)
    pd.testing.assert_frame_equal(vel.iloc[:3], vel_mut.iloc[:3])


@pytest.mark.unit
def test_behavioral_geo_impossibility_and_device_swap() -> None:
    df = _sample_transactions()
    beh = compute_behavioral_features(df)

    assert beh.loc[0, "is_new_device"] == 0.0
    assert beh.loc[2, "is_new_device"] == 1.0
    assert beh.loc[2, "device_fingerprint_changes"] == 1.0
    assert beh.loc[2, "payment_method_changes"] == 1.0

    expected_km = haversine_km(40.7128, -74.0060, 51.5074, -0.1278)
    assert beh.loc[2, "geo_distance_from_last_km"] == pytest.approx(expected_km, rel=1e-3)
    assert beh.loc[2, "geo_speed_kmh"] > 2000.0  # > 2000 km/h in 2.5h


@pytest.mark.unit
def test_graph_features_detect_shared_ring() -> None:
    base = pd.Timestamp("2024-03-01T12:00:00Z")
    ring_df = pd.DataFrame(
        {
            "transaction_id": [f"g{i}" for i in range(4)],
            "timestamp": [base + pd.Timedelta(minutes=i) for i in range(4)],
            "user_id": ["u1", "u2", "u3", "u4"],
            "card_id": ["c_shared", "c_shared", "c3", "c4"],
            "merchant_id": ["m_ring", "m_ring", "m_ring", "m_ring"],
            "device_id": ["d_shared", "d_shared", "d_shared", "d_shared"],
        }
    )
    builder = EntityGraphBuilder()
    feats = builder.fit_transform(ring_df)

    assert (feats["shared_device_count"] == 4.0).all()
    assert feats.loc[0, "shared_card_count"] == 2.0
    assert (feats["user_triangle_count"] > 0).all()
    assert (feats["user_pagerank"] > 0).all()

    subgraph = builder.export_subgraph(max_nodes=20)
    assert len(subgraph["nodes"]) > 0
    assert len(subgraph["edges"]) > 0


@pytest.mark.unit
def test_causal_entity_aggregates_no_target_leakage() -> None:
    base = pd.Timestamp("2024-03-01T12:00:00Z")
    df = pd.DataFrame(
        {
            "transaction_id": ["a1", "a2", "a3"],
            "timestamp": [base, base + pd.Timedelta(minutes=5), base + pd.Timedelta(minutes=10)],
            "user_id": ["u1", "u2", "u3"],
            "card_id": ["c1", "c2", "c3"],
            "merchant_id": ["m1", "m1", "m1"],
            "device_id": ["d1", "d1", "d1"],
            "ip_address": ["1.1.1.1", "1.1.1.1", "1.1.1.1"],
            "email_domain": ["evil.org", "evil.org", "evil.org"],
            "is_fraud": [1, 1, 0],
        }
    )
    agg = EntityRiskAggregator(prior_weight=10.0, prior_rate=0.02)
    res = agg.compute_causal_features(df)

    # First row must only reflect the prior (not its own label=1)
    assert res.loc[0, "merchant_fraud_rate_historical"] == pytest.approx(0.02)
    # Second row sees 1 prior fraud out of 1 prior txn -> (1 + 10*0.02)/(1+10) = 1.2/11
    assert res.loc[1, "merchant_fraud_rate_historical"] == pytest.approx(1.2 / 11.0, rel=1e-4)
    # Third row sees 2 prior frauds out of 2 prior txns -> (2 + 0.2)/12
    assert res.loc[2, "merchant_fraud_rate_historical"] == pytest.approx(2.2 / 12.0, rel=1e-4)


@pytest.mark.unit
def test_feature_store_and_pipeline_roundtrip(tmp_path) -> None:
    cfg = SyntheticConfig(n_users=60, n_merchants=15, n_days=10, txns_per_day=80, seed=11)
    raw_df = SyntheticFraudGenerator(cfg).generate()
    split_idx = int(len(raw_df) * 0.7)
    train_raw = raw_df.iloc[:split_idx].copy()
    val_raw = raw_df.iloc[split_idx:].copy()

    pipeline = FeaturePipeline()
    train_feat = pipeline.fit_transform(train_raw)
    val_feat = pipeline.transform(val_raw, history_df=train_raw)

    assert list(train_feat.columns) == list(val_feat.columns)
    assert not train_feat[pipeline.feature_columns].isna().any().any()
    assert not val_feat[pipeline.feature_columns].isna().any().any()

    fs = FeatureStore(offline_base_path=tmp_path / "features", version="v_test", use_memory_fallback=True)
    saved_path = fs.save_offline_features(train_feat)
    assert saved_path.exists()

    loaded = fs.get_offline_features(date_range=("2024-01-02", "2024-01-05"))
    assert len(loaded) > 0
    assert (loaded["timestamp"] >= pd.Timestamp("2024-01-02T00:00:00Z")).all()

    n_synced = fs.sync_latest_entities_to_online(train_raw, train_feat[pipeline.feature_columns])
    assert n_synced > 0

    sample_row = val_raw.iloc[0]
    online_ctx = fs.get_online_features(
        user_id=str(sample_row["user_id"]),
        merchant_id=str(sample_row["merchant_id"]),
    )
    assert len(online_ctx) > 0

    online_vec = pipeline.build_online_features(sample_row.to_dict(), online_ctx)
    assert list(online_vec.columns) == pipeline.feature_columns
    assert online_vec.shape == (1, len(pipeline.feature_columns))
    assert not np.isnan(online_vec.to_numpy()).any()
