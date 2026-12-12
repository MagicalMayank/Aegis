# From Notebook to Product: Full-Stack ML Engineering

Too many ML projects stop at a `.ipynb` file. Turning a fraud model into a commercial cybersecurity product requires bridging feature parity, async task orchestration, observability, and interactive UX.

## 1. Solving Train/Serve Skew with a Dual Feature Store
`FeatureStore` (`src/features/store.py`) + `FeaturePipeline` (`src/features/pipeline.py`) enforces one contract across both worlds:
- **Offline (Versioned Parquet):** Point-in-time `fit_transform` / `transform` materializes 60 leak-free features for training and MLflow experiments.
- **Online (Redis with TTL):** `get_online_features(user_id, merchant_id)` merges trailing user/merchant/card/device aggregates in milliseconds for real-time FastAPI inference.

## 2. Async Architecture: FastAPI + Celery + SQLite/PostgreSQL
- **Synchronous Scoring Path (`src/api/routes/predictions.py`):** Pre-warmed models + online state lookup score single transactions (`< 100ms` p99) and vectorized batches up to `10,000` rows.
- **Asynchronous Control Plane (`src/api/tasks.py`):** Celery workers handle drift checks, triggered retraining, and webhook alert batching off the request path.

## 3. Designing a Cybersecurity Command Center in SvelteKit 5
Instead of a generic admin template, we built a custom dark-theme UI (`#0A0A0F` void canvas, `#8B5CF6` electric violet, `JetBrains Mono` metrics) across 7 dedicated workspaces:
1. **Command Center:** Animated KPIs, `0–100` Threat Gauge, and live SSE transaction stream.
2. **Transaction Explorer:** Search, filter, batch triage, CSV export, and SHAP drill-down.
3. **Fraud Ring Analyzer:** Interactive D3 force-directed entity graph with Louvain communities.
4. **Model Monitor:** Feature PSI heatmap, rolling PR-AUC/ECE, and Champion/Challenger leaderboard.
5. **What-If Simulator:** Live scoring + SHAP + DiCE counterfactuals + sensitivity curve.
6. **Drift Simulator:** Interactive decay curves and strategy comparison.
7. **Settings:** Cost matrix, risk cutoff, webhooks, A/B split, and retraining cron.

By treating ML models, drift pipelines, APIs, and UX as one cohesive system, AEGIS bridges the gap between notebook research and shippable financial software.
