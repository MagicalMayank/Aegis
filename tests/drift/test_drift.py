"""Unit tests for statistical/stream drift detectors, adaptation, and simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.generators import SyntheticConfig, SyntheticFraudGenerator
from src.drift.adaptation import build_adapter
from src.drift.detectors import (
    DriftMonitor,
    StreamDriftSuite,
    chi_squared_test,
    jensen_shannon_divergence,
    kl_divergence,
    kolmogorov_smirnov_test,
    population_stability_index,
    wasserstein_distance_normalized,
)
from src.drift.simulators import ConceptDriftSimulator


@pytest.mark.unit
def test_statistical_drift_detectors_sensitivity() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=2000)
    same = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(1.8, 1.4, size=2000)

    assert population_stability_index(ref, same) < 0.10
    assert population_stability_index(ref, shifted) > 0.25

    assert kl_divergence(ref, same) < 0.05
    assert kl_divergence(ref, shifted) > 0.25

    assert jensen_shannon_divergence(ref, same) < 0.02
    assert jensen_shannon_divergence(ref, shifted) > 0.10

    ks_same = kolmogorov_smirnov_test(ref, same)
    ks_shift = kolmogorov_smirnov_test(ref, shifted)
    assert not ks_same["drifted"]
    assert ks_shift["drifted"]

    w_same = wasserstein_distance_normalized(ref, same)
    w_shift = wasserstein_distance_normalized(ref, shifted)
    assert w_shift["normalized_distance"] > w_same["normalized_distance"] * 5

    cat_ref = rng.choice(["grocery", "dining", "travel"], size=1000, p=[0.6, 0.3, 0.1])
    cat_shift = rng.choice(["grocery", "dining", "travel"], size=1000, p=[0.1, 0.2, 0.7])
    assert chi_squared_test(cat_ref, cat_shift)["drifted"]


@pytest.mark.unit
def test_stream_drift_suite_detects_step_change() -> None:
    suite = StreamDriftSuite(adwin_delta=0.01, ph_threshold=15.0)
    rng = np.random.default_rng(7)
    pre_events = []
    for _ in range(250):
        ev = suite.update(float(rng.uniform(0.0, 0.05)), binary_error=0)
        pre_events.append(ev["any_drift"])

    post_events = []
    for _ in range(250):
        ev = suite.update(float(rng.uniform(0.75, 0.99)), binary_error=1)
        post_events.append(ev["any_drift"])

    assert any(post_events)


@pytest.mark.unit
def test_drift_monitor_batch_and_rolling() -> None:
    rng = np.random.default_rng(1)
    ref_df = pd.DataFrame(
        {
            "amount": rng.lognormal(3.5, 0.5, size=600),
            "merchant_category": rng.choice(["grocery", "dining"], size=600, p=[0.7, 0.3]),
        }
    )
    cur_df = pd.DataFrame(
        {
            "amount": rng.lognormal(5.0, 0.8, size=600),
            "merchant_category": rng.choice(["grocery", "dining"], size=600, p=[0.2, 0.8]),
        }
    )
    monitor = DriftMonitor(
        reference_df=ref_df,
        numeric_features=["amount"],
        categorical_features=["merchant_category"],
    )
    report = monitor.evaluate_batch(cur_df)
    assert report.psi_alert
    assert "amount" in report.drifted_features
    assert report.retrain_recommended


@pytest.mark.unit
def test_concept_drift_simulator_scenarios_and_adapters() -> None:
    for strat in (
        "static_baseline",
        "periodic_retrain",
        "triggered_retrain",
        "online_learning",
        "ensemble_of_experts",
        "adaptive_threshold",
    ):
        adapter = build_adapter(strat)
        assert adapter.name

    sim = ConceptDriftSimulator(
        base_generator=SyntheticFraudGenerator(SyntheticConfig(n_users=150, n_merchants=30, n_days=30, txns_per_day=120, fraud_rate=0.03, seed=42)),
        txns_per_day=120,
        seed=42,
    )
    sudden = sim.simulate_sudden_drift(drift_day=14, days=28, adaptation_strategy="triggered_retrain")
    assert len(sudden.daily_metrics) > 0
    assert sudden.detection_delay_hours is not None

    gradual = sim.simulate_gradual_drift(days=24, magnitude=0.5, adaptation_strategy="triggered_retrain")
    assert len(gradual.daily_metrics) > 0

    adv = sim.simulate_adversarial_drift(days=20)
    assert "mean_attack_success_rate" in adv.extra
    assert adv.retrain_count > 0
