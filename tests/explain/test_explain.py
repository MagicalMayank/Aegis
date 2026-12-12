"""Unit tests for SHAP, natural-language explanations, and DiCE counterfactuals."""

from __future__ import annotations

import pytest

from src.data.generators import SyntheticConfig, SyntheticFraudGenerator
from src.data.loaders import temporal_train_val_test_split
from src.explain.counterfactuals import CounterfactualExplainer
from src.explain.natural_language import HistoricalFraudIndex, NaturalLanguageExplainer
from src.explain.shap_explainer import SHAPExplainer
from src.features.pipeline import FeaturePipeline
from src.models.ensemble import XGBoostModel


@pytest.fixture(scope="module")
def fitted_xgb_and_data():
    cfg = SyntheticConfig(n_users=100, n_merchants=20, n_days=14, txns_per_day=100, fraud_rate=0.04, seed=42)
    raw = SyntheticFraudGenerator(cfg).generate()
    tr_raw, va_raw, _ = temporal_train_val_test_split(
        raw, "2024-01-09T23:59:59Z", "2024-01-12T23:59:59Z"
    )
    pipe = FeaturePipeline()
    tr_f = pipe.fit_transform(tr_raw)
    va_f = pipe.transform(va_raw, history_df=tr_raw)
    feat_cols = pipe.feature_columns

    model = XGBoostModel(n_estimators=40, max_depth=4, seed=42)
    model.fit(tr_f[feat_cols], tr_f["is_fraud"].to_numpy())
    return model, tr_f, va_f, feat_cols


@pytest.mark.unit
def test_shap_local_global_dependence_and_interactions(fitted_xgb_and_data) -> None:
    model, tr_f, va_f, feat_cols = fitted_xgb_and_data
    explainer = SHAPExplainer(model, feat_cols)

    summary = explainer.global_summary(va_f.head(100), max_features=10)
    assert len(summary) == 10
    assert (summary["mean_abs_shap"] >= 0).all()

    fraud_rows = va_f[va_f["is_fraud"] == 1]
    row = fraud_rows.iloc[[0]] if not fraud_rows.empty else va_f.iloc[[0]]
    local = explainer.explain_transaction(row, top_k=5)
    assert len(local["contributions"]) == 5
    assert "shap_value" in local["contributions"][0]

    dep = explainer.dependence_data(va_f.head(50), "amount", "amount_ratio_vs_30d")
    assert len(dep["feature_values"]) == 50
    assert len(dep["shap_values"]) == 50

    inter = explainer.interaction_matrix(va_f.head(40), top_n_features=5)
    assert len(inter["features"]) == 5
    assert len(inter["matrix"]) == 5


@pytest.mark.unit
def test_natural_language_explainer_with_precedent_index(fitted_xgb_and_data) -> None:
    model, tr_f, va_f, feat_cols = fitted_xgb_and_data
    shap_exp = SHAPExplainer(model, feat_cols)
    hist_fraud = tr_f[tr_f["is_fraud"] == 1]
    idx = HistoricalFraudIndex(feat_cols, radius=6.0).fit(hist_fraud)
    nl = NaturalLanguageExplainer(fraud_index=idx)

    fraud_rows = va_f[va_f["is_fraud"] == 1]
    row = fraud_rows.iloc[[0]] if not fraud_rows.empty else va_f.iloc[[0]]
    prob = float(model.predict_proba(row[feat_cols])[0])
    local = shap_exp.explain_transaction(row, probability=prob, top_k=5)
    text = nl.generate(local, row, top_k=3)

    assert isinstance(text, str) and len(text) > 25
    assert "%" in text


@pytest.mark.unit
def test_dice_counterfactual_explainer(fitted_xgb_and_data) -> None:
    model, tr_f, va_f, feat_cols = fitted_xgb_and_data
    cf_exp = CounterfactualExplainer(
        model=model,
        reference_df=tr_f.head(400),
        feature_columns=feat_cols,
        mutable_features=["amount", "log_amount", "amount_ratio_vs_30d", "is_new_device"],
    )
    probs = model.predict_proba(va_f[feat_cols])
    high_idx = int(probs.argmax())
    query = va_f.iloc[[high_idx]]

    res = cf_exp.explain_counterfactuals(query, total_cfs=2, desired_class=0)
    assert "original_probability" in res
    assert isinstance(res["counterfactuals"], list)
    assert res["status"] == "ok"
    assert len(res["counterfactuals"]) >= 1
