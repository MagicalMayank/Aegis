"""Unit tests for Tier 1-3 models, stacking/blending ensembles, calibration, and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.generators import SyntheticConfig, SyntheticFraudGenerator
from src.data.loaders import temporal_train_val_test_split
from src.features.pipeline import FeaturePipeline
from src.models.anomaly import (
    AutoencoderModel,
    IsolationForestModel,
    LocalOutlierFactorModel,
    OneClassSVMModel,
)
from src.models.baseline import DecisionTreeRuleModel, LogisticRegressionModel, NaiveBayesModel
from src.models.ensemble import CatBoostModel, LightGBMModel, RandomForestModel, XGBoostModel
from src.models.ensemble_stack import BlendingFraudEnsemble, StackingFraudEnsemble
from src.pipeline.evaluate import (
    CostMatrix,
    ProbabilityCalibrator,
    evaluate_fraud_predictions,
    expected_calibration_error,
    optimize_threshold,
    rolling_temporal_cv_splits,
)
from src.pipeline.train import train_and_evaluate_suite


@pytest.fixture(scope="module")
def synthetic_feature_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = SyntheticConfig(n_users=120, n_merchants=25, n_days=18, txns_per_day=120, fraud_rate=0.03, seed=42)
    raw = SyntheticFraudGenerator(cfg).generate()
    tr_raw, va_raw, te_raw = temporal_train_val_test_split(
        raw, "2024-01-10T23:59:59Z", "2024-01-14T23:59:59Z"
    )
    pipe = FeaturePipeline()
    tr_f = pipe.fit_transform(tr_raw)
    va_f = pipe.transform(va_raw, history_df=tr_raw)
    te_f = pipe.transform(te_raw, history_df=pd.concat([tr_raw, va_raw], ignore_index=True))
    return tr_f, va_f, te_f


@pytest.mark.unit
def test_tier1_baselines_and_rule_extraction(synthetic_feature_splits) -> None:
    tr, va, te = synthetic_feature_splits
    cols = [c for c in tr.columns if c not in {"transaction_id", "timestamp", "user_id", "merchant_id", "is_fraud"}]
    X_tr, y_tr = tr[cols], tr["is_fraud"].to_numpy()
    X_te = te[cols]

    for model in (LogisticRegressionModel(), DecisionTreeRuleModel(max_depth=4, min_samples_leaf=5), NaiveBayesModel()):
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_te)
        assert probs.shape == (len(X_te),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    dt = DecisionTreeRuleModel(max_depth=3, min_samples_leaf=5).fit(X_tr, y_tr)
    rules = dt.extract_rules()
    assert "class:" in rules


@pytest.mark.unit
def test_tier2_tree_ensembles(synthetic_feature_splits) -> None:
    tr, va, te = synthetic_feature_splits
    cols = [c for c in tr.columns if c not in {"transaction_id", "timestamp", "user_id", "merchant_id", "is_fraud"}]
    X_tr, y_tr = tr[cols], tr["is_fraud"].to_numpy()
    X_va, y_va = va[cols], va["is_fraud"].to_numpy()
    X_te = te[cols]

    for model in (
        RandomForestModel(n_estimators=25, max_depth=8, min_samples_leaf=5),
        XGBoostModel(n_estimators=40, max_depth=4),
        LightGBMModel(n_estimators=40, num_leaves=15),
        CatBoostModel(iterations=40, depth=4),
    ):
        model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
        probs = model.predict_proba(X_te)
        assert probs.shape == (len(X_te),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


@pytest.mark.unit
def test_tier3_anomaly_detectors(synthetic_feature_splits) -> None:
    tr, _, te = synthetic_feature_splits
    cols = [c for c in tr.columns if c not in {"transaction_id", "timestamp", "user_id", "merchant_id", "is_fraud"}]
    X_tr, y_tr = tr[cols], tr["is_fraud"].to_numpy()
    X_te = te[cols]

    for model in (
        IsolationForestModel(n_estimators=30),
        LocalOutlierFactorModel(n_neighbors=15, max_fit_samples=500),
        OneClassSVMModel(max_fit_samples=400),
        AutoencoderModel(epochs=3, batch_size=128),
    ):
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_te)
        assert probs.shape == (len(X_te),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


@pytest.mark.unit
def test_stacking_and_blending_ensembles(synthetic_feature_splits) -> None:
    tr, va, te = synthetic_feature_splits
    cols = [c for c in tr.columns if c not in {"transaction_id", "timestamp", "user_id", "merchant_id", "is_fraud"}]
    X_tr, y_tr = tr[cols], tr["is_fraud"].to_numpy()
    X_va, y_va = va[cols], va["is_fraud"].to_numpy()
    X_te = te[cols]

    l0 = [
        XGBoostModel(n_estimators=30, max_depth=4),
        IsolationForestModel(n_estimators=30),
        AutoencoderModel(epochs=3, batch_size=128),
    ]
    stack = StackingFraudEnsemble(level0_models=l0).fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    probs_stack = stack.predict_proba(X_te)
    assert probs_stack.shape == (len(X_te),)
    assert np.all((probs_stack >= 0.0) & (probs_stack <= 1.0))

    blend = BlendingFraudEnsemble(models=l0, weights=(0.5, 0.3, 0.2))
    probs_blend = blend.predict_proba(X_te)
    assert probs_blend.shape == (len(X_te),)


@pytest.mark.unit
def test_calibration_thresholding_and_metrics_exclude_accuracy() -> None:
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.05, size=500)
    raw_scores = np.clip(0.15 + 0.65 * y + rng.normal(0, 0.12, size=500), 0.01, 0.99)

    for method in ("isotonic", "platt"):
        cal = ProbabilityCalibrator(method=method).fit(raw_scores[:250], y[:250])  # type: ignore[arg-type]
        cal_probs = cal.transform(raw_scores[250:])
        ece, diag = expected_calibration_error(y[250:], cal_probs)
        assert 0.0 <= ece <= 1.0
        assert len(diag["prob_true"]) == 10

    cm = CostMatrix(tp_benefit=500.0, fp_cost=15.0, fn_cost=500.0)
    thr, savings = optimize_threshold(y, raw_scores, cost_matrix=cm)
    assert 0.01 <= thr <= 0.99
    assert isinstance(savings, float)

    metrics = evaluate_fraud_predictions(y, raw_scores, threshold=thr, cost_matrix=cm)
    assert "accuracy" not in metrics
    for req in ("pr_auc", "roc_auc", "precision_at_1pct_fpr", "recall_at_1pct_fpr", "ece", "cost_savings", "mcc"):
        assert req in metrics


@pytest.mark.unit
def test_rolling_temporal_cv_and_end_to_end_suite(synthetic_feature_splits, tmp_path) -> None:
    tr, va, te = synthetic_feature_splits
    folds = rolling_temporal_cv_splits(tr, n_splits=3)
    assert len(folds) == 3
    for f_tr, f_va in folds:
        assert f_tr["timestamp"].max() <= f_va["timestamp"].min()

    results_df, champion = train_and_evaluate_suite(
        train_df=tr,
        val_df=va,
        test_df=te,
        model_names=["logistic_regression", "xgboost", "isolation_forest", "autoencoder", "stacking_ensemble"],
        output_dir=tmp_path / "models",
        enable_mlflow=False,
        fast_mode=True,
    )
    assert len(results_df) == 5
    assert (tmp_path / "models" / "champion" / "model.joblib").exists()
    assert (tmp_path / "models" / "benchmark_results.csv").exists()
    assert champion.test_metrics["pr_auc"] > 0.5
