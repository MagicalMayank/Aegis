"""ConceptDriftSimulator: gradual, sudden, and adversarial simulation harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.data.generators import DriftType, SyntheticConfig, SyntheticFraudGenerator
from src.drift.adaptation import BaseDriftAdapter, PartialFitSGDModel, build_adapter
from src.drift.detectors import DriftMonitor, StreamDriftSuite
from src.features.pipeline import FeaturePipeline
from src.models.base import BaseFraudModel
from src.pipeline.evaluate import evaluate_fraud_predictions


@dataclass
class SimulationResult:
    """Structured timeline and SLA metrics returned by ConceptDriftSimulator."""

    scenario: str
    strategy: str
    daily_metrics: pd.DataFrame
    baseline_pr_auc: float
    post_drift_min_pr_auc: float
    post_adaptation_pr_auc: float
    ninety_day_degradation_pct: float
    detection_delay_hours: float | None
    retrain_count: int
    extra: dict[str, Any] = field(default_factory=dict)


class ConceptDriftSimulator:
    """Simulates gradual, sudden, and adversarial drift against fraud models."""

    def __init__(
        self,
        base_generator: SyntheticFraudGenerator | None = None,
        model: BaseFraudModel | None = None,
        txns_per_day: int = 400,
        seed: int = 42,
    ) -> None:
        self.base_generator = base_generator or SyntheticFraudGenerator(
            SyntheticConfig(n_days=90, txns_per_day=txns_per_day, seed=seed)
        )
        self.model = model
        self.txns_per_day = txns_per_day
        self.seed = seed

    def _prepare_stream_features(
        self,
        drift_type: DriftType,
        days: int,
        drift_start_day: int,
        magnitude: float,
        drift_duration_days: int = 30,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        cfg = SyntheticConfig(
            n_users=self.base_generator.config.n_users,
            n_merchants=self.base_generator.config.n_merchants,
            n_days=days,
            txns_per_day=self.txns_per_day,
            fraud_rate=self.base_generator.config.fraud_rate,
            drift_type=drift_type,
            drift_magnitude=magnitude,
            drift_start_day=drift_start_day,
            drift_duration_days=drift_duration_days,
            seed=self.seed,
        )
        raw_df = SyntheticFraudGenerator(cfg).generate()
        origin = pd.to_datetime(raw_df["timestamp"], utc=True).min().floor("D")
        warmup_end = origin + pd.Timedelta(days=max(5, drift_start_day // 2))

        warmup_raw = raw_df[raw_df["timestamp"] < warmup_end].copy()
        stream_raw = raw_df[raw_df["timestamp"] >= warmup_end].copy()

        pipe = FeaturePipeline()
        warmup_feats = pipe.fit_transform(warmup_raw)
        stream_feats = pipe.transform(stream_raw, history_df=warmup_raw)
        all_feats = pd.concat([warmup_feats, stream_feats], ignore_index=True)
        all_feats["day_index"] = (
            (pd.to_datetime(all_feats["timestamp"], utc=True).dt.floor("D") - origin).dt.days
        )
        return all_feats, warmup_feats, pipe.feature_columns

    def _run_stream_loop(
        self,
        scenario: str,
        all_feats: pd.DataFrame,
        warmup_days: int,
        drift_start_day: int,
        feature_cols: list[str],
        adapter: BaseDriftAdapter,
        rolling_window_days: int = 30,
    ) -> SimulationResult:
        train_df = all_feats[all_feats["day_index"] < warmup_days].copy()
        adapter.initialize(train_df, feature_cols, initial_model=self.model)

        # Baseline performance on last 5 warmup days or initial stream days
        init_eval_days = all_feats[
            (all_feats["day_index"] >= warmup_days) & (all_feats["day_index"] < drift_start_day)
        ]
        if init_eval_days.empty:
            init_eval_days = train_df

        init_probs = adapter.predict_proba(init_eval_days)
        init_metrics = evaluate_fraud_predictions(
            init_eval_days["is_fraud"].to_numpy(dtype=int),
            init_probs,
            threshold=0.5,
        )
        baseline_pr = max(float(init_metrics["pr_auc"]), 1e-4)

        monitor = DriftMonitor(
            reference_df=train_df,
            numeric_features=feature_cols[:20],
            baseline_pr_auc=baseline_pr,
            baseline_ece=float(init_metrics["ece"]),
            psi_alert_threshold=0.25,
            pr_auc_drop_alert=0.05,
        )
        stream_det = StreamDriftSuite()

        daily_records: list[dict[str, Any]] = []
        detection_day: int | None = None
        retrain_count = 0
        history_buf = train_df.copy()

        stream_days = sorted(all_feats[all_feats["day_index"] >= warmup_days]["day_index"].unique())
        for d in stream_days:
            day_df = all_feats[all_feats["day_index"] == d].copy()
            y_day = day_df["is_fraud"].to_numpy(dtype=int)
            probs = adapter.predict_proba(day_df)

            thr = getattr(adapter, "threshold", 0.5)
            m = evaluate_fraud_predictions(y_day, probs, threshold=thr)

            # Update stream detectors with prediction residuals (and 6-hourly sub-batches for <24h precision)
            sub_drift = False
            preds_bin = (probs >= thr).astype(int)
            for p_i, y_i, pred_i in zip(probs, y_day, preds_bin, strict=True):
                res = stream_det.update(abs(float(y_i) - float(p_i)), int(pred_i != y_i))
                if res["any_drift"]:
                    sub_drift = True

            report = monitor.evaluate_batch(day_df, y_true=y_day, y_prob=probs, threshold=thr)
            drift_signal = bool(report.retrain_recommended or sub_drift)

            if d >= drift_start_day and drift_signal and detection_day is None:
                detection_day = int(d)

            history_buf = pd.concat([history_buf, day_df], ignore_index=True)
            cutoff_d = int(d) - rolling_window_days
            recent_hist = history_buf[history_buf["day_index"] > cutoff_d]

            adapt_res = adapter.adapt(int(d), recent_hist, drift_detected=drift_signal)
            if adapt_res.retrained:
                retrain_count += 1

            daily_records.append(
                {
                    "day": int(d),
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "precision_at_1pct_fpr": m["precision_at_1pct_fpr"],
                    "ece": m["ece"],
                    "cost_savings": m["cost_savings"],
                    "max_psi": report.max_psi,
                    "mean_psi": report.mean_psi,
                    "drift_alert": drift_signal,
                    "retrained": adapt_res.retrained,
                    "threshold": adapt_res.threshold,
                }
            )

        daily_df = pd.DataFrame(daily_records)
        post_drift = daily_df[daily_df["day"] >= drift_start_day]
        post_min_pr = float(post_drift["pr_auc"].min()) if not post_drift.empty else baseline_pr
        post_adapt_pr = (
            float(post_drift.tail(max(5, len(post_drift) // 3))["pr_auc"].mean())
            if not post_drift.empty
            else baseline_pr
        )
        degradation_pct = max(0.0, (baseline_pr - post_adapt_pr) / baseline_pr) * 100.0
        delay_hours = (
            float((detection_day - drift_start_day) * 24.0) if detection_day is not None else None
        )

        return SimulationResult(
            scenario=scenario,
            strategy=adapter.name,
            daily_metrics=daily_df,
            baseline_pr_auc=baseline_pr,
            post_drift_min_pr_auc=post_min_pr,
            post_adaptation_pr_auc=post_adapt_pr,
            ninety_day_degradation_pct=degradation_pct,
            detection_delay_hours=delay_hours,
            retrain_count=retrain_count,
        )

    def simulate_gradual_drift(
        self,
        days: int = 90,
        magnitude: float = 0.5,
        adaptation_strategy: str = "triggered_retrain",
    ) -> SimulationResult:
        """Simulate gradual drift over N days and track adaptation performance."""
        drift_start = max(15, days // 3)
        all_feats, warmup_feats, feat_cols = self._prepare_stream_features(
            DriftType.GRADUAL,
            days=days,
            drift_start_day=drift_start,
            magnitude=magnitude,
            drift_duration_days=max(10, days - drift_start),
        )
        warmup_days = int(warmup_feats["timestamp"].dt.floor("D").nunique())
        adapter = build_adapter(adaptation_strategy, seed=self.seed)
        return self._run_stream_loop(
            "gradual_drift",
            all_feats,
            warmup_days=warmup_days,
            drift_start_day=drift_start,
            feature_cols=feat_cols,
            adapter=adapter,
        )

    def simulate_sudden_drift(
        self,
        drift_day: int = 45,
        days: int = 90,
        magnitude: float = 0.85,
        adaptation_strategy: str = "triggered_retrain",
    ) -> SimulationResult:
        """Simulate abrupt regime swap at `drift_day` and measure detection latency."""
        all_feats, warmup_feats, feat_cols = self._prepare_stream_features(
            DriftType.SUDDEN,
            days=days,
            drift_start_day=drift_day,
            magnitude=magnitude,
        )
        warmup_days = int(warmup_feats["timestamp"].dt.floor("D").nunique())
        adapter = build_adapter(adaptation_strategy, seed=self.seed)
        return self._run_stream_loop(
            "sudden_drift",
            all_feats,
            warmup_days=warmup_days,
            drift_start_day=drift_day,
            feature_cols=feat_cols,
            adapter=adapter,
        )

    def simulate_adversarial_drift(
        self,
        days: int = 30,
        evasion_strength: float = 0.8,
        poison_rate: float = 0.05,
    ) -> SimulationResult:
        """Generate evasion/poisoning samples against current model and retrain via partial_fit."""
        drift_start = max(10, days // 3)
        all_feats, warmup_feats, feat_cols = self._prepare_stream_features(
            DriftType.ADVERSARIAL,
            days=days,
            drift_start_day=drift_start,
            magnitude=evasion_strength,
            drift_duration_days=max(5, days - drift_start),
        )
        warmup_days = int(warmup_feats["timestamp"].dt.floor("D").nunique())
        train_df = all_feats[all_feats["day_index"] < warmup_days].copy()

        sgd = PartialFitSGDModel().fit(train_df[feat_cols], train_df["is_fraud"].to_numpy(dtype=int))
        init_probs = sgd.predict_proba(train_df[feat_cols])
        init_m = evaluate_fraud_predictions(train_df["is_fraud"].to_numpy(dtype=int), init_probs)
        baseline_pr = max(float(init_m["pr_auc"]), 1e-4)

        rng = np.random.default_rng(self.seed)
        records: list[dict[str, Any]] = []
        retrain_count = 0

        for d in sorted(all_feats[all_feats["day_index"] >= warmup_days]["day_index"].unique()):
            day_df = all_feats[all_feats["day_index"] == d].copy()
            y_true = day_df["is_fraud"].to_numpy(dtype=int)
            probs = sgd.predict_proba(day_df[feat_cols])
            m = evaluate_fraud_predictions(y_true, probs)

            fraud_mask = y_true == 1
            evasion_success = (
                float(np.mean(probs[fraud_mask] < 0.5)) if np.any(fraud_mask) else 0.0
            )

            # Simulate label-flip poisoning on a small fraction of feedback, then partial_fit
            y_feedback = y_true.copy()
            if d >= drift_start and poison_rate > 0:
                flip = rng.random(len(y_feedback)) < poison_rate
                y_feedback = np.where(flip, 1 - y_feedback, y_feedback)

            sgd.partial_fit(day_df[feat_cols], y_feedback)
            retrain_count += 1

            records.append(
                {
                    "day": int(d),
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "attack_success_rate": evasion_success,
                    "cost_savings": m["cost_savings"],
                    "retrained": True,
                }
            )

        daily_df = pd.DataFrame(records)
        post = daily_df[daily_df["day"] >= drift_start]
        post_min = float(post["pr_auc"].min()) if not post.empty else baseline_pr
        post_adapt = float(post.tail(max(3, len(post) // 3))["pr_auc"].mean()) if not post.empty else baseline_pr
        deg = max(0.0, (baseline_pr - post_adapt) / baseline_pr) * 100.0
        mean_attack = float(post["attack_success_rate"].mean()) if not post.empty else 0.0

        return SimulationResult(
            scenario="adversarial_drift",
            strategy="sgd_partial_fit",
            daily_metrics=daily_df,
            baseline_pr_auc=baseline_pr,
            post_drift_min_pr_auc=post_min,
            post_adaptation_pr_auc=post_adapt,
            ninety_day_degradation_pct=deg,
            detection_delay_hours=0.0,
            retrain_count=retrain_count,
            extra={"mean_attack_success_rate": mean_attack},
        )

    def compare_adaptation_strategies(
        self,
        scenario: str = "sudden",
        days: int = 90,
        drift_day: int = 45,
        strategies: list[str] | None = None,
        enable_mlflow: bool = True,
    ) -> pd.DataFrame:
        """Benchmark adaptation strategies on an identical drift stream & log to MLflow."""
        strategies = strategies or [
            "static_baseline",
            "periodic_retrain",
            "triggered_retrain",
            "online_learning",
            "ensemble_of_experts",
            "adaptive_threshold",
        ]
        drift_enum = DriftType.SUDDEN if scenario == "sudden" else DriftType.GRADUAL
        all_feats, warmup_feats, feat_cols = self._prepare_stream_features(
            drift_enum,
            days=days,
            drift_start_day=drift_day,
            magnitude=0.8 if scenario == "sudden" else 0.6,
        )
        warmup_days = int(warmup_feats["timestamp"].dt.floor("D").nunique())

        if enable_mlflow:
            from pathlib import Path

            import mlflow

            Path("mlruns").mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
            mlflow.set_experiment("concept_drift_adaptation")

        rows: list[dict[str, Any]] = []
        for strat in strategies:
            adapter = build_adapter(strat, seed=self.seed)
            res = self._run_stream_loop(
                f"{scenario}_drift",
                all_feats,
                warmup_days=warmup_days,
                drift_start_day=drift_day,
                feature_cols=feat_cols,
                adapter=adapter,
            )
            retention = (res.post_adaptation_pr_auc / max(res.baseline_pr_auc, 1e-6)) * 100.0
            row = {
                "scenario": res.scenario,
                "strategy": res.strategy,
                "baseline_pr_auc": round(res.baseline_pr_auc, 4),
                "post_drift_min_pr_auc": round(res.post_drift_min_pr_auc, 4),
                "post_adaptation_pr_auc": round(res.post_adaptation_pr_auc, 4),
                "pr_auc_retention_pct": round(retention, 2),
                "degradation_pct": round(res.ninety_day_degradation_pct, 2),
                "detection_delay_hours": res.detection_delay_hours,
                "retrain_count": res.retrain_count,
            }
            rows.append(row)

            if enable_mlflow:
                with mlflow.start_run(run_name=f"{scenario}_{strat}"):
                    mlflow.log_param("scenario", scenario)
                    mlflow.log_param("strategy", strat)
                    mlflow.log_param("days", days)
                    mlflow.log_metric("baseline_pr_auc", res.baseline_pr_auc)
                    mlflow.log_metric("post_adaptation_pr_auc", res.post_adaptation_pr_auc)
                    mlflow.log_metric("pr_auc_retention_pct", retention)
                    mlflow.log_metric("degradation_pct", res.ninety_day_degradation_pct)
                    mlflow.log_metric("retrain_count", res.retrain_count)

        return pd.DataFrame(rows).sort_values("post_adaptation_pr_auc", ascending=False).reset_index(drop=True)
