# AEGIS — Enterprise-Grade AI Fraud Detection & Concept Drift Platform

AEGIS is a production-ready, full-stack financial fraud detection platform engineered for **non-stationary environments (concept drift)**, **sub-100ms real-time scoring**, **graph ring intelligence**, and **regulatory-grade explainable AI**.

---

## Core Capabilities

- **Real-Time & Batch Scoring:** Async FastAPI service + Redis/Parquet dual `FeatureStore` + Isotonic-calibrated `blending_ensemble` (`XGBoost + Isolation Forest + Autoencoder`) achieving **`0.9823` PR-AUC**, **`0.9802` Precision @ 1% FPR**, **`0.00037` ECE**, and **`< 100ms` p99** single-prediction latency.
- **Concept Drift Detection & Adaptation:** Statistical tests (`PSI > 0.25`, `KS`, `Chi-squared`, `KL`, `JSD`, `Wasserstein`) + streaming detectors (`ADWIN`, `DDM`, `EDDM`, `Page-Hinkley`, `HDDM_A`) + 5 adaptation strategies (`periodic`, `triggered`, `River ARF online learning`, `ensemble of experts`, `adaptive threshold`) benchmarked in MLflow.
- **Explainable AI (XAI):** Exact TreeSHAP local/global attributions (`pred_contribs=True` / `TreeExplainer`), natural-language analyst narratives with nearest historical fraud precedents, and genetic **DiCE** counterfactual recourse.
- **Graph Fraud Ring Intelligence:** Heterogeneous entity graph (`user ↔ merchant ↔ device ↔ card`) with Louvain community detection, PageRank, betweenness/degree centrality, and triangle counting.
- **7-Page Cybersecurity Command Center:** Built in **SvelteKit (Svelte 5)** + TailwindCSS + D3.js + Lucide (`Command Center`, `Transaction Explorer`, `Fraud Ring Analyzer`, `Model Monitor`, `What-If Simulator`, `Drift Simulator`, `Settings`).

---

## System Architecture

```mermaid
flowchart TB
    TXN["Incoming Transaction Stream"] --> FS["Dual Feature Store (Redis Online / Parquet Offline)"]
    FS --> ENS["Calibrated Blending Ensemble (XGBoost + IsoForest + Autoencoder)"]
    ENS --> API["FastAPI Async Scoring API (Render)"]
    ENS --> XAI["Explainability Engine (TreeSHAP + NL + DiCE)"]
    API --> UI["SvelteKit 5 Command Center (Vercel)"]
    XAI --> UI
    API --> DB["PostgreSQL / SQLite Persistence"]
    DB --> DRIFT["Drift Monitor (PSI / KS / ADWIN / Page-Hinkley)"]
    DRIFT -->|"Breach Alert"| CELERY["Celery Workers & MLflow Registry"]
    CELERY -->|"Promote Champion"| ENS
```

---

## Verified Benchmark Results

### Model Performance (Held-Out Temporal Test Split)
| Model | Tier | PR-AUC | ROC-AUC | Precision @ 1% FPR | Recall @ 1% FPR | ECE | Net Cost Savings |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`blending_ensemble` (Champion)** | Ensemble | **`0.9823`** | `0.9984` | **`0.9802`** | `0.9971` | **`0.00037`** | **`$172,395`** |
| `catboost` | Tier 2 | `0.9826` | `0.9942` | `0.9828` | `0.9885` | `0.00042` | `$169,410` |
| `lightgbm` | Tier 2 | `0.9801` | `0.9956` | `0.9829` | `0.9914` | `0.00036` | `$170,410` |
| `xgboost` | Tier 2 | `0.9799` | `0.9942` | `0.9885` | `0.9885` | `0.00031` | `$169,440` |
| `stacking_ensemble` | Ensemble | `0.9771` | `0.9941` | `0.9856` | `0.9885` | `0.00039` | `$169,425` |

### Concept Drift Adaptation (90-Day Sudden Regime Swap @ Day 45)
| Strategy | Baseline PR-AUC | Min Post-Drift PR-AUC | Post-Adaptation PR-AUC | Retention | Detection Delay |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `static_baseline` (control) | `0.9995` | `0.1825` | `0.4693` | `46.95%` | — |
| `triggered_retrain` (PSI/ADWIN) | `0.9995` | `0.5898` | **`1.0000`** | **`100.05%`** | **`0.0h`** (`< 24h`) |
| `ensemble_of_experts` | `0.9995` | **`0.8135`** | **`1.0000`** | **`100.05%`** | **`0.0h`** (`< 24h`) |
| `online_learning_river` (ARF) | `0.8906` | `1.0000` | **`1.0000`** | **`112.29%`** | **`0.0h`** |

---

## Quick Start (Local Development)

### 1. Backend & ML Pipeline
```bash
# Create & activate Python 3.10+ environment
C:\Users\%USERNAME%\.pyenv\pyenv-win\versions\3.10.5\python.exe -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps

# Generate synthetic data, train models, or run drift simulations
python scripts/generate_synthetic_data.py
python scripts/train_model.py
python scripts/run_drift_simulation.py

# Start FastAPI backend
uvicorn src.api.main:app --reload --port 8000
```

### 2. Frontend (SvelteKit 5)
```bash
cd frontend
npm install
npm run dev   # http://localhost:5173 (proxies /api -> localhost:8000)
```

### 3. Tests & Quality Gates
```bash
ruff check src tests
pytest --cov=src --cov-fail-under=70
```

---

## Deployment (Vercel + Render)

- **Backend on Render:** Connect this repository to Render using [render.yaml](./render.yaml) (or [Dockerfile](./Dockerfile)). Configure `CORS_ORIGINS` with your Vercel URL and `DATABASE_URL` / `REDIS_URL` if attaching managed Render Postgres/Redis (SQLite + in-memory TTL store fallbacks work automatically).
- **Frontend on Vercel:** Import `frontend/` in Vercel (configured via [vercel.json](./frontend/vercel.json)) and set environment variable `VITE_API_URL=https://<your-render-service>.onrender.com`.

---

## Documentation & Writing
- [RESEARCH.md](./RESEARCH.md) — Fraud typologies, drift taxonomy, academic synthesis, and commercial platform studies.
- [ARCHITECTURE.md](./ARCHITECTURE.md) — System design, latency budgets, Feature Store contract, and deployment topology.
- [API.md](./API.md) — REST endpoints, payloads, and error codes.
- [docs/DEMO_SCRIPT.md](./docs/DEMO_SCRIPT.md) — 5-minute product walkthrough script.
- Technical Blog Series: [01_production_fraud_detection.md](./docs/blog/01_production_fraud_detection.md) · [02_concept_drift_financial_ml.md](./docs/blog/02_concept_drift_financial_ml.md) · [03_explainable_ai_fraud_analysts.md](./docs/blog/03_explainable_ai_fraud_analysts.md) · [04_notebook_to_fullstack_ml.md](./docs/blog/04_notebook_to_fullstack_ml.md)
