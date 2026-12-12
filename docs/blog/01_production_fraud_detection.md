# Building a Production Fraud Detection System

Most online fraud tutorials start with `train_test_split(..., test_size=0.2)` on a balanced or SMOTE-resampled dataset and report `99.8% accuracy`. In banking, every single one of those choices fails on day one of production.

Here is how we engineered **AEGIS** from first principles to behave like a commercial risk platform.

## 1. Accuracy Is Useless; Temporal Splits Are Non-Negotiable
With a realistic `0.17%–1.5%` fraud rate, a trivial model predicting "legit" achieves `99%+` accuracy while losing millions. Worse, random splits allow future transactions (and tomorrow's fraud ring) to leak into training features.

In AEGIS (`src/data/loaders.py`, `src/pipeline/evaluate.py`):
- All training, validation, and testing splits are **strictly chronological** (`validate_no_future_leakage`).
- Every rolling velocity counter (`1h`, `6h`, `24h`, `7d`, `30d`), behavioral entropy metric, and Bayesian-smoothed entity fraud rate (`src/features/`) uses `np.searchsorted(..., side="left")` over sorted nanosecond timestamps so row $i$ never observes row $i$ or any future event.
- We evaluate strictly on **PR-AUC**, **Precision @ 1% FPR**, **Expected Calibration Error (ECE)**, and **Net Dollar Savings** (`TP×$500 − FP×$15 − FN×$500`).

## 2. Defense in Depth: Supervised Trees + Unsupervised Anomaly Detectors
Adversaries probe single decision boundaries. To counter that, AEGIS blends:
- **XGBoost / LightGBM / CatBoost** for crisp tabular boundary separation (`PR-AUC 0.9826` standalone CatBoost, `0.9799` XGBoost).
- **Isolation Forest + PyTorch Autoencoder** trained on normal transactions to surface novel, out-of-distribution attacks before labels even arrive.
- **Isotonic Calibration & Cost-Optimal Thresholding:** On held-out temporal test data, our `blending_ensemble` (`0.50 XGBoost + 0.30 IsolationForest + 0.20 Autoencoder`) achieved **`0.9823` PR-AUC**, **`0.9802` Precision @ 1% FPR**, **`0.00037` ECE**, and **`$172,395` net savings**.

## 3. Hitting `< 100ms` p99 Serving Latency
During FastAPI load tests, we initially hit a surprising `~343ms` p99 latency on single-row scoring. Profiling revealed two hidden bottlenecks:
1. `IsolationForest(n_jobs=-1)` triggered joblib IPC serialization overhead on 1-row batches.
2. Building 60 features via multiple DataFrame concatenations added ~45ms per request.

Rewriting `FeaturePipeline.build_online_features()` to construct a single NumPy row directly from Redis/memory entity lookups (`< 0.5ms`) and precomputing static leaf-depth tables for `IsolationForest` (`6.17ms`, `0.0` numerical diff) brought single-row scoring comfortably under the `< 100ms` p99 SLA.
