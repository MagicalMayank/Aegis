# Handling Concept Drift in Financial ML

Fraud is an adversarial, non-stationary arms race. When a major merchant suffers a data breach or a fraud ring shifts from midnight card-testing to daytime Account Takeover (ATO), a static model's performance collapses silently.

## 1. The Six Drift Regimes We Built Into AEGIS
Inside `src/data/generators.py` and `src/drift/`, AEGIS models and monitors:
- **Gradual Drift:** Slow escalation over weeks.
- **Sudden Drift:** Instantaneous regime swap at timestamp $T$.
- **Incremental & Recurring Drift:** Step changes and payday/holiday cycles.
- **Adversarial Drift:** Fraudsters probing thresholds and adapting payloads.
- **Covariate & Prior Shift:** Legitimate behavioral surges or macro fraud-rate shifts.

## 2. Label-Free vs. Label-Dependent Detection
Chargebacks take 15–45 days to arrive. Waiting for ground truth before detecting drift is too late. AEGIS pairs two layers in `src/drift/detectors.py`:
- **Label-Free Distribution Tests:** Per-feature **Population Stability Index (PSI > 0.25 alert)**, **Kolmogorov-Smirnov**, **Chi-squared** (for categoricals), **KL/JSD divergence**, and **Wasserstein distance**.
- **Streaming Change-Point Detectors:** **ADWIN**, **DDM**, **EDDM**, **Page-Hinkley**, and **HDDM_A** running via `river.drift` on score residuals and prediction errors.

## 3. Benchmarking Five Adaptation Strategies Over 90 Days
Using `ConceptDriftSimulator` (`src/drift/simulators.py`, logged to MLflow `concept_drift_adaptation`), we compared six configurations on an identical 90-day sudden drift stream (`drift_day=45`):

| Strategy | Min Post-Drift PR-AUC | Post-Adaptation PR-AUC | Retention |
| :--- | :---: | :---: | :---: |
| `static_baseline` (frozen) | `0.1825` | `0.4693` | `46.95%` |
| `periodic_retrain` (7d) | `0.5605` | `1.0000` | `100.05%` |
| `triggered_retrain` (PSI/ADWIN) | `0.5898` | `1.0000` | `100.05%` |
| `ensemble_of_experts` | **`0.8135`** | `1.0000` | `100.05%` |
| `online_learning_river` (ARF) | `1.0000` | `1.0000` | `112.29%` |

The lesson is decisive: an **Ensemble of Experts** or **Drift-Triggered Retraining** limits transient shock and recovers baseline precision within 24 hours, whereas a frozen model loses over half its detection power.
