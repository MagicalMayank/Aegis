"""Monitoring service for drift telemetry, rolling performance, and simulations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.drift.detectors import DriftMonitor
from src.pipeline.inference import InferenceService


class MonitoringService:
    """Computes drift reports, rolling PR-AUC/ECE series, and A/B benchmarks."""

    def __init__(self, inference_service: InferenceService) -> None:
        self.inference = inference_service

    def get_drift_status(self) -> dict[str, Any]:
        """Compute per-feature PSI/KS/KL/JSD/Wasserstein across recent vs baseline windows."""
        self.inference.load()
        feats = self.inference.reference_features
        if feats.empty or len(feats) < 100:
            return {
                "psi_alert": False,
                "max_psi": 0.0,
                "mean_psi": 0.0,
                "drifted_features": [],
                "retrain_recommended": False,
                "features": [],
                "summary": "Insufficient reference data",
            }

        mid = len(feats) // 2
        ref_slice = feats.iloc[:mid]
        cur_slice = feats.iloc[mid:]
        num_cols = [c for c in self.inference.feature_columns if not c.endswith("_code")][:20]

        monitor = DriftMonitor(
            reference_df=ref_slice,
            numeric_features=num_cols,
            baseline_pr_auc=float(self.inference.test_metrics.get("pr_auc", 0.95)),
            baseline_ece=float(self.inference.test_metrics.get("ece", 0.01)),
        )

        y_true = cur_slice["is_fraud"].to_numpy(dtype=int) if "is_fraud" in cur_slice.columns else None
        y_prob = None
        if self.inference.model is not None and y_true is not None:
            raw_p = self.inference.model.predict_proba(cur_slice[self.inference.feature_columns])
            y_prob = (
                self.inference.calibrator.transform(raw_p)
                if self.inference.calibrator is not None
                else raw_p
            )

        report = monitor.evaluate_batch(
            cur_slice,
            y_true=y_true,
            y_prob=y_prob,
            threshold=self.inference.threshold,
        )
        return {
            "psi_alert": report.psi_alert,
            "max_psi": round(report.max_psi, 4),
            "mean_psi": round(report.mean_psi, 4),
            "drifted_features": report.drifted_features,
            "pr_auc_delta": round(report.pr_auc_delta, 4),
            "calibration_ece_delta": round(report.calibration_ece_delta, 4),
            "retrain_recommended": report.retrain_recommended,
            "summary": report.summary,
            "features": report.feature_metrics.round(4).to_dict(orient="records"),
        }

    def get_performance_status(self) -> dict[str, Any]:
        """Return rolling PR-AUC/Precision@K/ECE series, model leaderboard, and SHAP drift."""
        self.inference.load()
        bench_path = Path("artifacts/models/benchmark_results.csv")
        leaderboard: list[dict[str, Any]] = []
        if bench_path.exists():
            leaderboard = pd.read_csv(bench_path).round(4).to_dict(orient="records")

        rolling: list[dict[str, Any]] = []
        shap_importance: list[dict[str, Any]] = []
        feats = self.inference.reference_features
        if not feats.empty and self.inference.model is not None and "is_fraud" in feats.columns:
            scored = feats.copy()
            raw_p = self.inference.model.predict_proba(scored[self.inference.feature_columns])
            scored["pred_prob"] = (
                self.inference.calibrator.transform(raw_p)
                if self.inference.calibrator is not None
                else raw_p
            )
            rolling_df = DriftMonitor.rolling_performance_series(
                scored, window_days=3, threshold=self.inference.threshold
            )
            if not rolling_df.empty:
                rolling = rolling_df.round(4).to_dict(orient="records")

            if self.inference.shap_explainer is not None:
                shap_early = self.inference.shap_explainer.global_summary(
                    feats.head(200), max_features=10
                )
                shap_late = self.inference.shap_explainer.global_summary(
                    feats.tail(200), max_features=10
                )
                merged_shap = shap_early[["feature", "mean_abs_shap"]].merge(
                    shap_late[["feature", "mean_abs_shap"]],
                    on="feature",
                    how="outer",
                    suffixes=("_early", "_recent"),
                ).fillna(0.0)
                shap_importance = merged_shap.round(4).to_dict(orient="records")

        # Include persisted drift adaptation benchmark if present
        drift_bench_path = Path("artifacts/drift/adaptation_benchmark.csv")
        adaptation_benchmark: list[dict[str, Any]] = []
        if drift_bench_path.exists():
            adaptation_benchmark = pd.read_csv(drift_bench_path).round(4).to_dict(orient="records")

        return {
            "champion_model": self.inference.model_version,
            "champion_metrics": self.inference.test_metrics,
            "rolling_series": rolling,
            "leaderboard": leaderboard,
            "shap_importance_drift": shap_importance,
            "adaptation_benchmark": adaptation_benchmark,
            "health_score": round(
                float(np.clip(self.inference.test_metrics.get("pr_auc", 0.95) * 100.0, 0.0, 100.0)),
                1,
            ),
        }

    def run_drift_simulation(
        self,
        scenario: str = "sudden",
        magnitude: float = 0.6,
        days: int = 45,
        adaptation_strategy: str = "triggered_retrain",
    ) -> dict[str, Any]:
        """Run an on-demand ConceptDriftSimulator trajectory for the Drift Simulator UI."""
        from src.drift.simulators import ConceptDriftSimulator

        sim = ConceptDriftSimulator(txns_per_day=180, seed=42)
        if scenario == "sudden":
            res = sim.simulate_sudden_drift(
                drift_day=max(10, days // 2),
                days=days,
                magnitude=magnitude,
                adaptation_strategy=adaptation_strategy,
            )
            ctrl = sim.simulate_sudden_drift(
                drift_day=max(10, days // 2),
                days=days,
                magnitude=magnitude,
                adaptation_strategy="static_baseline",
            )
        elif scenario == "adversarial":
            res = sim.simulate_adversarial_drift(days=days, evasion_strength=magnitude)
            ctrl = sim.simulate_gradual_drift(
                days=days, magnitude=magnitude, adaptation_strategy="static_baseline"
            )
        else:
            res = sim.simulate_gradual_drift(
                days=days, magnitude=magnitude, adaptation_strategy=adaptation_strategy
            )
            ctrl = sim.simulate_gradual_drift(
                days=days, magnitude=magnitude, adaptation_strategy="static_baseline"
            )

        return {
            "scenario": res.scenario,
            "strategy": res.strategy,
            "baseline_pr_auc": round(res.baseline_pr_auc, 4),
            "post_drift_min_pr_auc": round(res.post_drift_min_pr_auc, 4),
            "post_adaptation_pr_auc": round(res.post_adaptation_pr_auc, 4),
            "degradation_pct": round(res.ninety_day_degradation_pct, 2),
            "detection_delay_hours": res.detection_delay_hours,
            "retrain_count": res.retrain_count,
            "daily_metrics": res.daily_metrics.round(4).to_dict(orient="records"),
            "static_baseline_metrics": ctrl.daily_metrics.round(4).to_dict(orient="records"),
        }
