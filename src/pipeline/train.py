"""Temporal training, calibration, threshold tuning, and MLflow tracking pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml

from src.features.store import FeatureStore
from src.models.anomaly import (
    AutoencoderModel,
    IsolationForestModel,
    LocalOutlierFactorModel,
    OneClassSVMModel,
)
from src.models.base import BaseFraudModel
from src.models.baseline import DecisionTreeRuleModel, LogisticRegressionModel, NaiveBayesModel
from src.models.ensemble import CatBoostModel, LightGBMModel, RandomForestModel, XGBoostModel
from src.models.ensemble_stack import BlendingFraudEnsemble, StackingFraudEnsemble
from src.pipeline.evaluate import (
    CostMatrix,
    ProbabilityCalibrator,
    evaluate_fraud_predictions,
    optimize_threshold,
)

META_COLUMNS = {"transaction_id", "timestamp", "user_id", "merchant_id", "is_fraud"}


@dataclass
class TrainedArtifact:
    """Bundled champion/challenger model with calibrator, threshold, and metrics."""

    model_name: str
    model: BaseFraudModel
    calibrator: ProbabilityCalibrator
    threshold: float
    feature_columns: list[str]
    test_metrics: dict[str, float]


def extract_feature_matrix(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Split feature DataFrame into aligned X matrix and binary target array."""
    cols = feature_columns or [c for c in df.columns if c not in META_COLUMNS]
    X = df[cols].astype(np.float32)
    y = df["is_fraud"].to_numpy(dtype=int)
    return X, y


def build_model_registry(seed: int = 42, fast_mode: bool = False) -> dict[str, BaseFraudModel]:
    """Instantiate the configured Tier 1-3 model benchmark suite."""
    n_est = 120 if fast_mode else 400
    ae_epochs = 8 if fast_mode else 20
    return {
        "logistic_regression": LogisticRegressionModel(seed=seed),
        "decision_tree": DecisionTreeRuleModel(seed=seed),
        "naive_bayes": NaiveBayesModel(),
        "random_forest": RandomForestModel(n_estimators=min(n_est, 250), seed=seed),
        "xgboost": XGBoostModel(n_estimators=n_est, seed=seed),
        "lightgbm": LightGBMModel(n_estimators=n_est, seed=seed),
        "catboost": CatBoostModel(iterations=n_est, seed=seed),
        "isolation_forest": IsolationForestModel(n_estimators=150 if fast_mode else 200, seed=seed),
        "local_outlier_factor": LocalOutlierFactorModel(
            max_fit_samples=5000 if fast_mode else 20000, seed=seed
        ),
        "one_class_svm": OneClassSVMModel(
            max_fit_samples=3000 if fast_mode else 10000, seed=seed
        ),
        "autoencoder": AutoencoderModel(epochs=ae_epochs, seed=seed),
    }


def _configure_mlflow(tracking_uri: str | None, experiment_name: str) -> None:
    uri = tracking_uri or "sqlite:///mlruns/mlflow.db"
    if uri.startswith("http"):
        # Fall back cleanly to local SQLite store if MLflow server is offline
        try:
            import httpx

            httpx.get(uri, timeout=1.0)
        except Exception:
            Path("mlruns").mkdir(parents=True, exist_ok=True)
            uri = "sqlite:///mlruns/mlflow.db"
    elif uri.startswith("sqlite:///"):
        db_path = Path(uri.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)


def train_and_evaluate_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config_path: str | Path = "configs/model_config.yaml",
    model_names: list[str] | None = None,
    output_dir: str | Path = "artifacts/models",
    enable_mlflow: bool = True,
    fast_mode: bool = False,
) -> tuple[pd.DataFrame, TrainedArtifact]:
    """Train Tier 1-3 models + stacking/blending ensembles, calibrate, and log to MLflow."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"].get("random_seed", 42))
    cm_cfg = cfg["cost_matrix"]
    cost_matrix = CostMatrix(
        tp_benefit=float(cm_cfg["tp_benefit"]),
        fp_cost=float(cm_cfg["fp_cost"]),
        fn_cost=float(cm_cfg["fn_cost"]),
        tn_benefit=float(cm_cfg.get("tn_benefit", 0.0)),
        analyst_review_minutes=float(cm_cfg.get("analyst_review_minutes", 12.0)),
    )
    calib_method = cfg.get("calibration", {}).get("method", "isotonic")

    feature_cols = [c for c in train_df.columns if c not in META_COLUMNS]
    X_train, y_train = extract_feature_matrix(train_df, feature_cols)
    X_val, y_val = extract_feature_matrix(val_df, feature_cols)
    X_test, y_test = extract_feature_matrix(test_df, feature_cols)

    # Split validation chronologically: first 50% for early stopping / Level-1 meta-learner,
    # second 50% for unbiased calibration & cost-threshold optimization.
    val_mid = max(1, len(X_val) // 2)
    X_val_fit, y_val_fit = X_val.iloc[:val_mid], y_val[:val_mid]
    X_val_cal, y_val_cal = X_val.iloc[val_mid:], y_val[val_mid:]
    if len(np.unique(y_val_cal)) < 2 or len(np.unique(y_val_fit)) < 2:
        X_val_fit, y_val_fit = X_val, y_val
        X_val_cal, y_val_cal = X_val, y_val

    registry = build_model_registry(seed=seed, fast_mode=fast_mode)
    selected = model_names or (
        list(registry.keys()) + ["stacking_ensemble", "blending_ensemble"]
    )

    if enable_mlflow:
        _configure_mlflow(
            cfg["project"].get("mlflow_tracking_uri"),
            cfg["project"].get("baseline_experiment", "fraud_detection_baseline"),
        )

    trained_models: dict[str, BaseFraudModel] = {}
    records: list[dict[str, Any]] = []
    artifacts_by_name: dict[str, TrainedArtifact] = {}

    # Fit standalone base models first
    for name in selected:
        if name in ("stacking_ensemble", "blending_ensemble"):
            continue
        if name not in registry:
            raise ValueError(f"Unknown model '{name}'")
        model = registry[name]
        t0 = time.perf_counter()
        model.fit(X_train, y_train, X_val=X_val_fit, y_val=y_val_fit)
        train_sec = time.perf_counter() - t0
        trained_models[name] = model

        art = _calibrate_evaluate_and_log(
            model=model,
            train_sec=train_sec,
            X_val_cal=X_val_cal,
            y_val_cal=y_val_cal,
            X_test=X_test,
            y_test=y_test,
            feature_cols=feature_cols,
            calib_method=calib_method,
            cost_matrix=cost_matrix,
            enable_mlflow=enable_mlflow,
        )
        artifacts_by_name[name] = art
        records.append({"model": name, "tier": model.tier, "train_sec": round(train_sec, 2), **art.test_metrics})

    # Fit stacking & blending ensembles if requested (reusing Level-0 components when already trained)
    for ens_name in ("stacking_ensemble", "blending_ensemble"):
        if ens_name not in selected:
            continue
        t0 = time.perf_counter()
        l0 = _build_or_reuse_level0(trained_models, X_train, y_train, X_val_fit, y_val_fit, seed, fast_mode)
        if ens_name == "stacking_ensemble":
            ens: BaseFraudModel = StackingFraudEnsemble(level0_models=l0, seed=seed)
            # Level-0 models are already fitted above; fit meta-learner directly
            meta_X = ens._level0_matrix(X_val_fit)
            ens.meta_learner.fit(meta_X, y_val_fit)
        else:
            ens = BlendingFraudEnsemble(models=l0, weights=(0.50, 0.30, 0.20), seed=seed)
        train_sec = time.perf_counter() - t0

        art = _calibrate_evaluate_and_log(
            model=ens,
            train_sec=train_sec,
            X_val_cal=X_val_cal,
            y_val_cal=y_val_cal,
            X_test=X_test,
            y_test=y_test,
            feature_cols=feature_cols,
            calib_method=calib_method,
            cost_matrix=cost_matrix,
            enable_mlflow=enable_mlflow,
        )
        artifacts_by_name[ens_name] = art
        records.append({"model": ens_name, "tier": ens.tier, "train_sec": round(train_sec, 2), **art.test_metrics})

    results_df = pd.DataFrame(records).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    # Select champion from candidates meeting all production SLAs (PR-AUC, P@1%FPR, ECE),
    # ranked by net dollar cost savings (business objective); fall back to highest PR-AUC.
    targets = cfg.get("targets", {})
    min_pr = float(targets.get("pr_auc_min", 0.85))
    min_p1 = float(targets.get("precision_at_1pct_fpr_min", 0.80))
    max_ece = float(targets.get("ece_max", 0.05))
    qualified = results_df[
        (results_df["pr_auc"] >= min_pr)
        & (results_df["precision_at_1pct_fpr"] >= min_p1)
        & (results_df["ece"] <= max_ece)
    ]
    if not qualified.empty:
        champion_name = str(
            qualified.sort_values(["cost_savings", "pr_auc"], ascending=False).iloc[0]["model"]
        )
    else:
        champion_name = str(results_df.iloc[0]["model"])
    champion = artifacts_by_name[champion_name]

    # Save champion + all candidate summaries locally for serving & explainability
    out_root = Path(output_dir)
    champ_dir = out_root / "champion"
    champ_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion.model, champ_dir / "model.joblib")
    joblib.dump(champion.calibrator, champ_dir / "calibrator.joblib")
    with open(champ_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": champion.model_name,
                "threshold": champion.threshold,
                "feature_columns": champion.feature_columns,
                "test_metrics": champion.test_metrics,
            },
            f,
            indent=2,
        )
    results_df.to_csv(out_root / "benchmark_results.csv", index=False)

    # Also persist xgboost reference if trained (used by TreeSHAP when champion is an ensemble)
    if "xgboost" in artifacts_by_name:
        joblib.dump(artifacts_by_name["xgboost"].model, out_root / "xgboost_tree.joblib")

    return results_df, champion


def _build_or_reuse_level0(
    trained_models: dict[str, BaseFraudModel],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int,
    fast_mode: bool,
) -> list[BaseFraudModel]:
    needed: list[tuple[str, BaseFraudModel]] = [
        ("xgboost", XGBoostModel(n_estimators=120 if fast_mode else 400, seed=seed)),
        ("isolation_forest", IsolationForestModel(n_estimators=150 if fast_mode else 200, seed=seed)),
        ("autoencoder", AutoencoderModel(epochs=8 if fast_mode else 20, seed=seed)),
    ]
    resolved: list[BaseFraudModel] = []
    for name, fresh in needed:
        if name in trained_models:
            resolved.append(trained_models[name])
        else:
            fresh.fit(X_train, y_train, X_val=X_val, y_val=y_val)
            trained_models[name] = fresh
            resolved.append(fresh)
    return resolved


def _calibrate_evaluate_and_log(
    model: BaseFraudModel,
    train_sec: float,
    X_val_cal: pd.DataFrame,
    y_val_cal: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: list[str],
    calib_method: str,
    cost_matrix: CostMatrix,
    enable_mlflow: bool,
) -> TrainedArtifact:
    val_raw = model.predict_proba(X_val_cal)
    calibrator = ProbabilityCalibrator(method=calib_method)  # type: ignore[arg-type]
    calibrator.fit(val_raw, y_val_cal)
    val_cal = calibrator.transform(val_raw)

    best_thr, _ = optimize_threshold(y_val_cal, val_cal, cost_matrix=cost_matrix)

    t_inf0 = time.perf_counter()
    test_raw = model.predict_proba(X_test)
    test_cal = calibrator.transform(test_raw)
    inf_ms_per_1k = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(X_test) / 1000.0, 1e-6)

    metrics = evaluate_fraud_predictions(
        y_test,
        test_cal,
        threshold=best_thr,
        cost_matrix=cost_matrix,
    )
    metrics["inference_ms_per_1k"] = float(round(inf_ms_per_1k, 2))

    if enable_mlflow:
        with mlflow.start_run(run_name=model.name):
            mlflow.log_param("model_name", model.name)
            mlflow.log_param("tier", model.tier)
            mlflow.log_param("calibration_method", calib_method)
            mlflow.log_param("optimal_threshold", best_thr)
            mlflow.log_param("n_features", len(feature_cols))
            for k, v in model.get_params().items():
                mlflow.log_param(k, str(v)[:250])
            mlflow.log_metric("train_sec", train_sec)
            for mk, mv in metrics.items():
                mlflow.log_metric(mk, float(mv))

    return TrainedArtifact(
        model_name=model.name,
        model=model,
        calibrator=calibrator,
        threshold=best_thr,
        feature_columns=feature_cols,
        test_metrics=metrics,
    )


def load_offline_splits_from_store(
    feature_config_path: str | Path = "configs/feature_config.yaml",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-materialized train, val, and test feature tables from FeatureStore."""
    fs = FeatureStore.from_config(feature_config_path)
    tr = fs.get_offline_features(filename="train_features.parquet")
    va = fs.get_offline_features(filename="val_features.parquet")
    te = fs.get_offline_features(filename="test_features.parquet")
    return tr, va, te
