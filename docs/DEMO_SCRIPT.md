# AEGIS 5-Minute Live Demo Script

Total Runtime: **5:00**

---

## [0:00 – 0:30] 1. The Problem & Mission (30s)
- **Hook:** "Financial fraud isn't static—the moment you ship a classifier, adversaries adapt. Static fraud models suffer silent concept drift, uncalibrated probabilities, and black-box declines that analysts can't audit."
- **Introduce AEGIS:** "AEGIS is a full-stack fraud intelligence platform engineered around three pillars: sub-100ms real-time ensemble scoring, automated concept-drift detection and recovery, and regulatory-ready explainability."

## [0:30 – 2:30] 2. Command Center, Explorer & Fraud Ring Analyzer (2m)
- **Command Center (`/`):**
  - Walk through the 4 live KPI cards (Transactions Tracked, Fraud Detected count + `$` prevented, 7-day Precision @ 1% FPR `98.0%`, Model Health `98.2/100`) and the animated `0–100` Threat Gauge.
  - Watch the live SSE transaction stream fly in color-coded by risk tier (`LOW / MEDIUM / HIGH / CRITICAL`).
  - Click **Investigate** on a `CRITICAL` alert to open the SHAP breakdown modal and click **Approve / Reject** to show live analyst triage persistence.
- **Transaction Explorer (`/explorer`):**
  - Filter by `CRITICAL` risk and minimum dollar amount, select multiple rows for batch assignment/approval, and click **Inspect SHAP** to inspect local TreeSHAP contributions, the plain-English rationale, and nearest historical confirmed fraud matches.
- **Fraud Ring Analyzer (`/rings`):**
  - Show the D3 force-directed heterogeneous graph (`users ↔ merchants ↔ devices ↔ cards`), Louvain community clusters highlighting shared-device/shared-card rings, and click a high-risk node to inspect its PageRank, degree centrality, and ego-network.

## [2:30 – 3:30] 3. Concept Drift Simulator & Model Monitor (1m)
- **Model Monitor (`/monitor`):**
  - Highlight the 16-feature PSI/KL heatmap (`PSI > 0.25` alert threshold), rolling PR-AUC/ECE chart, and Champion vs. Challenger leaderboard (`blending_ensemble`: `PR-AUC 0.9823`, `ECE 0.00037`, net savings `\$172,395`).
- **Drift Simulator (`/drift`):**
  - Select **Sudden Regime Swap** (`magnitude=0.8`, `45 days`), compare **Triggered Retrain (PSI/ADWIN)** vs. **Static Baseline**, and trigger **Run Simulation**.
  - Point out how the static model collapses when the unseen fraud ring hits (`53%` decay over 90d in benchmarks), whereas AEGIS detects the sudden shift in `< 24h` and recovers `100%` of baseline PR-AUC.

## [3:30 – 4:30] 4. What-If Simulator & Explainability (1m)
- **What-If Simulator (`/what-if`):**
  - Configure an Account Takeover / impossible-travel scenario: `amount = $1,450`, `03:15 UTC`, London coordinates, `dev_ato_unknown`.
  - Run **Simulate Transaction Risk** → show the `HIGH/CRITICAL` score, natural-language explanation citing the top-3 SHAP drivers, the `SHAPForcePlot`, the **DiCE genetic counterfactual** (*"what minimal change flips this decision to low risk?"*), and the amount sensitivity curve.

## [4:30 – 5:00] 5. Technical Highlights & Closing (30s)
- Recap engineering rigor:
  - Strictly causal `FeaturePipeline` + dual Parquet/Redis `FeatureStore` (zero future leakage).
  - Temporal splits only, cost-matrix threshold optimization (`TP×$500 − FP×$15 − FN×$500`), Isotonic calibration (`ECE = 0.00037`).
  - Cached Cython leaf-depth scoring on `IsolationForest` cutting single-row API latency below `100ms` p99.
  - Deployed on **Vercel** (SvelteKit 5) + **Render** (FastAPI + MLflow + Celery).
