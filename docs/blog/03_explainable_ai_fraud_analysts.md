# Explainable AI for Fraud Analysts & Regulatory Compliance

Under GDPR Article 22, US ECOA/FCRA adverse-action rules, and banking model risk standards (SR 11-7), a risk score without an auditable rationale is unusable. Worse, fraud analysts triaging dozens of alerts per hour cannot interpret a raw 60-dimensional feature vector.

## 1. Fast Exact TreeSHAP (`src/explain/shap_explainer.py`)
AEGIS extracts exact additive feature attributions per transaction using native C++ XGBoost `pred_contribs=True` (and `shap.TreeExplainer` for LightGBM/CatBoost/RandomForest). Beyond local force plots, `SHAPExplainer` exposes:
- Global `mean(|SHAP|)` summaries for model governance.
- Feature dependence arrays and pairwise SHAP interaction matrices (`pred_interactions=True`).
- Early-vs-recent SHAP importance drift tracking in the **Model Monitor** UI.

## 2. From SHAP Numbers to Natural-Language Narratives
Analysts think in domain stories, not log-odds. `NaturalLanguageExplainer` (`src/explain/natural_language.py`) translates the top-3 SHAP drivers alongside user baselines and a `NearestNeighbors` index of confirmed historical frauds (`HistoricalFraudIndex`):

> *"Flagged at 87.4% fraud risk because: amount ($1,450.00) is 12.1x the user's 30-day average ($119.80); transaction timing deviates by 6.4h from the account's normal active window; shared device linked across 4 distinct accounts (ring signal); similar to 38 confirmed historical fraud cases."*

## 3. Actionable Recourse via DiCE Counterfactuals
In the **What-If Simulator**, `CounterfactualExplainer` (`src/explain/counterfactuals.py`) uses **DiCE (`method="genetic"`)** constrained strictly to actionable inputs (`amount`, `hour_of_day_deviation`, `merchant_category_code`, `is_new_device`) to answer: *"What minimal change would flip this flagged transaction to cleared?"* Giving analysts both **why** a transaction fired and **how close** it sits to the decision boundary dramatically cuts false-positive escalations.
