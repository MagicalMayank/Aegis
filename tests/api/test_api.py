"""API integration & latency SLA tests using FastAPI TestClient."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.integration
def test_health_and_kpis(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    k = client.get("/api/v1/transactions/kpis")
    assert k.status_code == 200
    body = k.json()
    assert "transactions_today" in body
    assert "model_health_score" in body
    assert "threat_index" in body


@pytest.mark.integration
def test_predict_single_and_latency_sla(client: TestClient) -> None:
    payload = {
        "user_id": "usr_00010",
        "merchant_id": "m_0005",
        "merchant_category": "electronics",
        "amount": 1850.0,
        "is_card_present": 0,
        "include_explanation": True,
    }
    # Warm-up call
    first = client.post("/api/v1/predict", json=payload)
    assert first.status_code == 200
    data = first.json()
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    assert len(data["explanation"]) > 10

    latencies = []
    for i in range(25):
        p = {**payload, "amount": 50.0 + i * 25.0, "include_explanation": False}
        resp = client.post("/api/v1/predict", json=p)
        assert resp.status_code == 200
        latencies.append(resp.json()["latency_ms"])

    p99_ms = float(np.percentile(latencies, 99))
    assert p99_ms < 100.0, f"p99 latency {p99_ms:.2f}ms exceeded 100ms SLA"


@pytest.mark.integration
def test_predict_batch_and_triage(client: TestClient) -> None:
    txns = [
        {"user_id": f"usr_{i:05d}", "merchant_id": "m_0001", "amount": 25.0 + i * 5}
        for i in range(50)
    ]
    r = client.post("/api/v1/predict/batch", json={"transactions": txns})
    assert r.status_code == 200
    assert r.json()["count"] == 50

    lst = client.get("/api/v1/transactions?limit=5")
    assert lst.status_code == 200
    items = lst.json()["items"]
    assert len(items) > 0

    tid = items[0]["transaction_id"]
    tr = client.post(
        "/api/v1/transactions/triage",
        json={"transaction_ids": [tid], "action": "INVESTIGATING", "assigned_analyst": "analyst_1"},
    )
    assert tr.status_code == 200
    assert tr.json()["updated"] == 1


@pytest.mark.integration
def test_explain_what_if_and_graph(client: TestClient) -> None:
    lst = client.get("/api/v1/transactions?limit=1")
    tid = lst.json()["items"][0]["transaction_id"]

    exp = client.get(f"/api/v1/explain/{tid}")
    assert exp.status_code == 200
    assert "natural_language_explanation" in exp.json()
    assert "shap" in exp.json()

    not_found = client.get("/api/v1/explain/nonexistent_id_999")
    assert not_found.status_code == 404

    wif = client.post(
        "/api/v1/explain/what-if?include_counterfactuals=false",
        json={"user_id": "usr_00010", "merchant_id": "m_0005", "amount": 2400.0},
    )
    assert wif.status_code == 200
    assert len(wif.json()["amount_sensitivity"]) == 12

    gr = client.get("/api/v1/graph/fraud-rings?max_nodes=40")
    assert gr.status_code == 200
    assert "nodes" in gr.json() and "edges" in gr.json()


@pytest.mark.integration
def test_monitoring_simulate_and_settings(client: TestClient) -> None:
    d = client.get("/api/v1/monitor/drift")
    assert d.status_code == 200
    assert "max_psi" in d.json()

    p = client.get("/api/v1/monitor/performance")
    assert p.status_code == 200
    assert "champion_model" in p.json()

    sim = client.post(
        "/api/v1/simulate/drift",
        json={"scenario": "sudden", "magnitude": 0.7, "days": 16, "adaptation_strategy": "triggered_retrain"},
    )
    assert sim.status_code == 200
    assert len(sim.json()["daily_metrics"]) > 0

    s0 = client.get("/api/v1/settings")
    assert s0.status_code == 200
    s1 = client.put("/api/v1/settings", json={"risk_cutoff": 0.62, "fp_cost": 18.0})
    assert s1.status_code == 200
    assert s1.json()["risk_cutoff"] == pytest.approx(0.62)
