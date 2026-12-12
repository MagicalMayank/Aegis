# AEGIS System Architecture

## 1. System Overview & High-Level Topology

AEGIS is architected as a dual-loop real-time risk platform separating the **sub-100ms online scoring path** from **asynchronous drift monitoring, explainability heavy-lifting, and model retraining**.

```mermaid
flowchart LR
    subgraph Client["SvelteKit Command Center (Svelte 5 + D3 + Plotly)"]
        UI1["Command Center & Live Stream"]
        UI2["Explorer & Fraud Ring Graph"]
        UI3["Model Monitor & Simulators"]
    end

    subgraph API["FastAPI Async Gateway"]
        PRED["/api/v1/predict & /batch"]
        EXP["/api/v1/explain/{id}"]
        MON["/api/v1/monitor/*"]
        SIM["/api/v1/simulate/drift"]
    end

    subgraph OnlineState["Low-Latency State"]
        REDIS["Redis Feature Store + Pub/Sub"]
        MEM["In-Memory Champion/Challenger Models"]
    end

    subgraph AsyncWorkers["Celery Workers & Beat"]
        DRIFT["Drift Detectors (PSI/KS/ADWIN/Evidently)"]
        TRAIN["Retraining & Calibration Jobs"]
        XAI["DiCE Counterfactuals & Graph Refresh"]
    end

    subgraph Storage["Durable Storage & Registry"]
        PG["PostgreSQL (Txns, Alerts, Audit, Config)"]
        PARQUET["Versioned Parquet Offline Store"]
        MLF["MLflow Model Registry & Experiments"]
    end

    Client <-->|"REST + SSE/WS"| API
    PRED --> REDIS
    PRED --> MEM
    PRED -->|"Async persist"| PG
    EXP --> MEM
    EXP --> PG
    MON --> PG
    SIM --> AsyncWorkers
    AsyncWorkers --> PARQUET
    AsyncWorkers --> MLF
    AsyncWorkers --> REDIS
    MLF -->|"Hot-reload champion"| MEM
```

---

## 2. Data Flow & Latency Budget

### 2.1 Real-Time Inference Path (`POST /api/v1/predict`)
Target: **p99 < 100ms**, **1,000 predictions/sec** horizontally scalable across Uvicorn workers.

| Stage | Operation | Target Budget |
| :--- | :--- | :--- |
| 1. Request Validation | Pydantic schema validation + entity key extraction | `< 2 ms` |
| 2. Online Feature Lookup | Single pipelined Redis `MGET` via `FeatureStore.get_online_features()` | `< 8 ms` |
| 3. Inline Feature Computation | Ratio/z-score/time-delta & cyclical transforms against cached baselines | `< 5 ms` |
| 4. Model Inference | Champion stack/GBDT scoring + isotonic calibration | `< 15 ms` |
| 5. Fast Explainability | TreeSHAP top-3 attribution + NL template assembly (optional inline or cached) | `< 25 ms` |
| 6. Async Side-Effects | Non-blocking Redis state update + PostgreSQL transaction/alert write + stream publish | `< 10 ms` (queued) |
| **Total Synchronous Budget** | | **`~65 ms` (< 100ms p99 SLA)** |

### 2.2 Offline Training & Drift Adaptation Loop
1. **Ingestion & Validation:** Raw/synthetic transactions pass Pandera schema checks (`src/data/validators.py`) and land in `data/processed/`.
2. **Point-in-Time Feature Materialization:** `src/features/` builds causal velocity, behavioral, graph, and smoothed entity aggregates into partitioned Parquet (`FeatureStore.get_offline_features()`).
3. **Temporal Training & Calibration:** `src/pipeline/train.py` trains Tier 1–4 models on chronological splits, calibrates probabilities (isotonic/Platt), sweeps thresholds `0.01–0.99` against the configured FP/FN cost matrix, and logs artifacts to MLflow (`fraud_detection_baseline`).
4. **Continuous Drift Detection:** Celery Beat periodically runs statistical tests (PSI, KS, Chi-squared, KL, JSD, Wasserstein) and stream detectors (ADWIN, DDM, EDDM, Page-Hinkley, HDDM).
5. **Automated Adaptation:** On threshold breach (e.g., `PSI > 0.25` across >= 20% of key features or rolling PR-AUC drop `> 0.05`), Celery triggers retraining/calibration on a rolling window, evaluates Challenger vs. Champion, and promotes if cost savings & calibration targets pass.

---

## 3. Dual Feature Store Architecture (`src/features/`)

To eliminate train/serve skew, both offline and online pipelines share the same feature definitions configured in `configs/feature_config.yaml`:

- **Class Contract (`FeatureStore`):**
  - `get_online_features(user_id, merchant_id, card_id=None, device_id=None) -> dict`
  - `get_offline_features(date_range: tuple[datetime, datetime]) -> pd.DataFrame`
  - `compute_and_store(features: dict, entity_key: str, ttl: int | None = None) -> None`
- **Feature Families:**
  1. **Velocity (`velocity.py`):** `1h/6h/24h/7d/30d` counts per user/card/device, `7d/30d/90d` rolling spend mean/std, user amount z-score, `time_since_last_txn`, cyclical hour/day deviations, merchant repeat flag.
  2. **Behavioral (`behavioral.py`):** Lifetime value, account age, category entropy, Haversine geographic radius & impossible-travel speed check, device/payment method change counts.
  3. **Graph (`graph.py`):** Bipartite/heterogeneous graph (`user ↔ merchant ↔ device ↔ card`) updated on rolling 30-day snapshots; degree/betweenness centrality, Louvain community ID & ring density, `shared_device_count`, `shared_card_count`, PageRank, triangle count.
  4. **Entity Aggregates (`aggregation.py`):** Bayesian-smoothed (`prior_weight=20`) historical fraud rates for merchant, card-at-merchant, device, IP, and email domain.

---

## 4. Model Rationale & Stacking Strategy (`src/models/`)

Why multiple model tiers?
- **Tier 1 (LogReg, Decision Tree, Naive Bayes):** Interpretable baseline floor, fast linear sanity check, and human-readable decision rules.
- **Tier 2 (XGBoost, LightGBM, CatBoost, Random Forest):** State-of-the-art performance on heterogeneous tabular velocity/behavioral features with native missing-value handling and fast TreeSHAP support.
- **Tier 3 (Isolation Forest, LOF, One-Class SVM, Autoencoder):** Unsupervised/semi-supervised anomaly detectors trained predominantly on legitimate traffic to catch novel/zero-day fraud rings before labels exist.
- **Tier 4 (Sequence GRU/Transformer & Graph Neural Network):** Captures temporal ordering of user sessions (ATO) and multi-hop relational structure (mule networks).
- **Stacking Ensemble (`ensemble_stack.py`):**
  - **Level 0:** `XGBoost` (supervised tabular boundary) + `Isolation Forest` (tree isolation anomaly score) + `Autoencoder` (nonlinear reconstruction error).
  - **Level 1:** Regularized `Logistic Regression` meta-learner trained out-of-fold on temporal validation slices, calibrated with **Isotonic Regression** (`ECE < 0.05`).

---

## 5. Concept Drift Strategy (`src/drift/`)

AEGIS addresses both **label-free covariate/feature drift** and **label-dependent performance drift**:
- **Immediate Signals (no labels needed):** Per-feature PSI (`> 0.25` alert), KS test (`p < 0.01`), Chi-squared for categoricals, KL/JSD divergence, Wasserstein distance, and prediction score distribution shift.
- **Streaming Error Signals (as disputes/labels arrive):** ADWIN, DDM, EDDM, Page-Hinkley, HDDM.
- **Adaptation Comparison Harness (`ConceptDriftSimulator`):** Benchmarks 5 strategies on identical synthetic drift streams (`gradual`, `sudden`, `adversarial`, `seasonal`) inside MLflow experiment `"concept_drift_adaptation"`:
  1. Periodic rolling retraining (7d/30d)
  2. Drift-triggered retraining (`cooldown=24h`)
  3. Online incremental learning (`River` Adaptive Random Forest)
  4. Weighted ensemble of temporal experts
  5. Dynamic FPR-anchored / cost-optimal threshold adaptation

---

## 6. Explainability Architecture (`src/explain/`)

- **Local & Global SHAP:** `TreeExplainer` on the primary GBDT component gives exact additive contributions in milliseconds (`shap_explainer.py`).
- **Natural-Language Narrative (`natural_language.py`):** Maps top-3 positive/negative SHAP drivers into human-readable templates enriched with relative baselines (e.g., *"12x user 30-day average"*) and nearest historical confirmed fraud count.
- **Actionable Counterfactuals (`counterfactuals.py`):** `DiCE` (`method="genetic"`) searches constrained perturbations over mutable transaction inputs (`amount`, `hour`, `merchant_category`) asynchronously or on-demand for the What-If Simulator.

---

## 7. Frontend & Design System (`frontend/`)

- **Stack:** SvelteKit (Svelte 5 runes), TailwindCSS, Motion, D3.js (force-directed Fraud Ring graph + custom SHAP force plot), Plotly (rolling performance, PSI heatmap, partial dependence).
- **Cybersecurity Theme:** Void-black canvas (`#0A0A0F` → `#22222F`), primary electric violet (`#8B5CF6`), semantic threat tiers (`#EF4444` Critical, `#F97316` High, `#EAB308` Medium, `#22C55E` Low), `Inter` display + `JetBrains Mono` metric typography.
- **7 Operational Surfaces:** Command Center, Transaction Explorer, Fraud Ring Analyzer, Model Monitor, What-If Simulator, Drift Simulator, and Settings.

---

## 8. Deployment & Observability Topology

- **Backend (Render):** Deployed via `render.yaml` Blueprint or `Dockerfile` running `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`. Uses PostgreSQL (`DATABASE_URL`) and Redis (`REDIS_URL`) when provisioned, with automatic local SQLite + in-memory TTL store fallback for zero-dependency evaluation.
- **Frontend (Vercel):** SvelteKit 5 application under `frontend/` (`frontend/vercel.json`) communicating with the Render FastAPI service via `VITE_API_URL`.
- **Quality Gates:** Ruff linting, pytest unit/integration suite (`> 70%` coverage), Locust load script (`scripts/locustfile.py`), and GitHub Actions CI (`test.yml`).
