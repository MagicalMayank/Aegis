# AEGIS REST API Reference

Base URL: `http://localhost:8000` (OpenAPI interactive docs at `/docs`).

## Health
- `GET /health` → `{"status": "ok", "model_version": "blending_ensemble", "redis_connected": "true|false"}`

## Real-Time & Batch Scoring
### `POST /api/v1/predict`
Score a single transaction under the `< 100ms` p99 SLA.
- **Request:**
  ```json
  {
    "user_id": "usr_00042",
    "merchant_id": "m_0012",
    "merchant_category": "electronics",
    "amount": 1450.0,
    "is_card_present": 0
  }
  ```
- **Response (`200`):**
  ```json
  {
    "transaction_id": "txn_a1b2c3d4e5f6",
    "fraud_probability": 0.8742,
    "risk_level": "CRITICAL",
    "flagged": true,
    "threshold": 0.55,
    "explanation": "Flagged at 87.4% fraud risk because: ...",
    "top_features": [{"feature": "amount_ratio_vs_30d", "shap_value": 1.42}],
    "model_version": "blending_ensemble",
    "latency_ms": 14.8
  }
  ```

### `POST /api/v1/predict/batch`
Vectorized batch scoring for up to `10,000` transactions (`{"transactions": [...]}`).

## Explainability & What-If
- `GET /api/v1/explain/{transaction_id}?include_counterfactuals=false` — Returns TreeSHAP local attributions, natural-language explanation, nearest historical fraud IDs, and optional DiCE counterfactuals (`404` if ID unknown).
- `POST /api/v1/explain/what-if?include_counterfactuals=true` — Evaluates a hypothetical transaction with SHAP, NL narrative, DiCE recourse, and an amount sensitivity curve.

## Monitoring, Drift Simulation & Graph
- `GET /api/v1/monitor/drift` — Per-feature PSI, KS, KL, JSD, Wasserstein, and retraining recommendation.
- `GET /api/v1/monitor/performance` — Rolling PR-AUC/ECE series, model leaderboard, SHAP importance drift, and adaptation benchmark.
- `POST /api/v1/simulate/drift` — Runs `ConceptDriftSimulator` (`scenario`: `sudden|gradual|adversarial`, `magnitude`, `days`, `adaptation_strategy`).
- `GET /api/v1/graph/fraud-rings?max_nodes=120` — Heterogeneous entity subgraph (`nodes`, `edges`, Louvain communities, fraud probabilities).

## Operations & Settings
- `GET /api/v1/transactions` — Paginated, filterable Transaction Explorer (`risk_level`, `min_amount`, `search`).
- `GET /api/v1/transactions/kpis` — Command Center KPIs & threat index.
- `POST /api/v1/transactions/triage` — Batch analyst actions (`APPROVED`, `REJECTED`, `INVESTIGATING`, `ASSIGNED`).
- `GET /api/v1/transactions/stream` — Server-Sent Events (SSE) live scored stream.
- `GET /api/v1/settings` & `PUT /api/v1/settings` — Risk cutoff, FP/FN cost matrix, webhooks, A/B traffic %, retraining schedule.

## Error Codes
- `404 Not Found`: Unknown `transaction_id` on `/api/v1/explain/{transaction_id}`.
- `422 Unprocessable Entity`: Invalid Pydantic payload (e.g., negative `amount`, batch > 10,000, invalid `scenario`).
