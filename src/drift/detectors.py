"""Statistical distribution tests, online stream detectors, and drift monitoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from river.drift import ADWIN, PageHinkley
from river.drift.binary import DDM, EDDM, HDDM_A
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, entropy, ks_2samp, wasserstein_distance

from src.pipeline.evaluate import evaluate_fraud_predictions


def _histogram_probs(
    ref: np.ndarray,
    cur: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Build aligned, Laplace-smoothed discrete probability distributions."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) == 0 or len(c) == 0:
        uniform = np.full(bins, 1.0 / bins)
        return uniform, uniform

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(r, quantiles))
    if len(edges) < 2:
        edges = np.linspace(float(r.min()) - 1e-3, float(r.max()) + 1e-3, bins + 1)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    r_cnt, _ = np.histogram(r, bins=edges)
    c_cnt, _ = np.histogram(c, bins=edges)
    r_prob = (r_cnt.astype(np.float64) + eps) / (len(r) + eps * len(r_cnt))
    c_prob = (c_cnt.astype(np.float64) + eps) / (len(c) + eps * len(c_cnt))
    return r_prob, c_prob


def population_stability_index(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI). Alert if > 0.25."""
    p, q = _histogram_probs(ref, cur, bins=bins)
    return float(np.sum((q - p) * np.log(q / p)))


def kl_divergence(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Compute discrete Kullback-Leibler divergence D_KL(cur || ref)."""
    p, q = _histogram_probs(ref, cur, bins=bins)
    return float(entropy(q, p))


def jensen_shannon_divergence(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Compute bounded Jensen-Shannon divergence (squared JS distance in [0, ln(2)])."""
    p, q = _histogram_probs(ref, cur, bins=bins)
    js_dist = float(jensenshannon(p, q, base=np.e))
    return float(js_dist ** 2)


def kolmogorov_smirnov_test(
    ref: np.ndarray,
    cur: np.ndarray,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Two-sample Kolmogorov-Smirnov test for continuous feature shift."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 2 or len(c) < 2:
        return {"statistic": 0.0, "p_value": 1.0, "drifted": False}
    res = ks_2samp(r, c)
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "drifted": bool(res.pvalue < alpha),
    }


def chi_squared_test(
    ref: pd.Series | np.ndarray,
    cur: pd.Series | np.ndarray,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Pearson Chi-squared contingency test for categorical feature drift."""
    r_counts = pd.Series(ref).astype(str).value_counts()
    c_counts = pd.Series(cur).astype(str).value_counts()
    cats = sorted(set(r_counts.index) | set(c_counts.index))
    if len(cats) < 2:
        return {"statistic": 0.0, "p_value": 1.0, "drifted": False}

    table = np.vstack(
        [
            [int(r_counts.get(k, 0)) for k in cats],
            [int(c_counts.get(k, 0)) for k in cats],
        ]
    )
    # Remove columns that are zero in both rows
    nonzero = table.sum(axis=0) > 0
    table = table[:, nonzero]
    if table.shape[1] < 2:
        return {"statistic": 0.0, "p_value": 1.0, "drifted": False}

    stat, p_val, _, _ = chi2_contingency(table)
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "drifted": bool(p_val < alpha),
    }


def wasserstein_distance_normalized(ref: np.ndarray, cur: np.ndarray) -> dict[str, float]:
    """Compute raw and reference-IQR/std-normalized 1D Wasserstein distance."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) == 0 or len(c) == 0:
        return {"distance": 0.0, "normalized_distance": 0.0}
    dist = float(wasserstein_distance(r, c))
    scale = max(float(np.std(r)), 1e-6)
    return {"distance": dist, "normalized_distance": float(dist / scale)}


class StreamDriftSuite:
    """Unified wrapper over River streaming detectors: ADWIN, DDM, EDDM, Page-Hinkley, HDDM."""

    def __init__(self, adwin_delta: float = 0.002, ph_threshold: float = 50.0) -> None:
        self.adwin = ADWIN(delta=adwin_delta)
        self.page_hinkley = PageHinkley(min_instances=30, delta=0.005, threshold=ph_threshold)
        self.ddm = DDM(warm_start=30, warning_threshold=2.0, drift_threshold=3.0)
        self.eddm = EDDM(warm_start=30, alpha=0.95, beta=0.90)
        self.hddm = HDDM_A(drift_confidence=0.001, warning_confidence=0.005)
        self.history: list[dict[str, Any]] = []

    def update(self, score_or_residual: float, binary_error: int | None = None) -> dict[str, bool]:
        """Update continuous and binary stream detectors with one observation."""
        self.adwin.update(float(score_or_residual))
        self.page_hinkley.update(float(score_or_residual))

        err_val = int(binary_error) if binary_error is not None else int(score_or_residual > 0.5)
        self.ddm.update(err_val)
        self.eddm.update(err_val)
        self.hddm.update(err_val)

        events = {
            "adwin": bool(self.adwin.drift_detected),
            "page_hinkley": bool(self.page_hinkley.drift_detected),
            "ddm": bool(self.ddm.drift_detected),
            "eddm": bool(self.eddm.drift_detected),
            "hddm_a": bool(self.hddm.drift_detected),
        }
        events["any_drift"] = any(events.values())
        self.history.append(events)
        return events


@dataclass
class DriftReport:
    """Aggregated statistical & performance drift summary for a batch."""

    feature_metrics: pd.DataFrame
    drifted_features: list[str]
    max_psi: float
    mean_psi: float
    psi_alert: bool
    performance_metrics: dict[str, float] = field(default_factory=dict)
    pr_auc_delta: float = 0.0
    calibration_ece_delta: float = 0.0
    retrain_recommended: bool = False
    summary: str = ""


class DriftMonitor:
    """Monitors feature distributions (PSI/KS/KL/JSD/Wasserstein/Chi2) & rolling metrics."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        numeric_features: list[str],
        categorical_features: list[str] | None = None,
        baseline_pr_auc: float = 0.90,
        baseline_ece: float = 0.01,
        psi_alert_threshold: float = 0.25,
        pr_auc_drop_alert: float = 0.05,
    ) -> None:
        self.reference_df = reference_df.copy()
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features or []
        self.baseline_pr_auc = baseline_pr_auc
        self.baseline_ece = baseline_ece
        self.psi_alert_threshold = psi_alert_threshold
        self.pr_auc_drop_alert = pr_auc_drop_alert

    def evaluate_batch(
        self,
        current_df: pd.DataFrame,
        y_true: np.ndarray | None = None,
        y_prob: np.ndarray | None = None,
        threshold: float = 0.5,
    ) -> DriftReport:
        rows: list[dict[str, Any]] = []
        for col in self.numeric_features:
            if col not in current_df.columns or col not in self.reference_df.columns:
                continue
            ref_vals = self.reference_df[col].to_numpy(dtype=np.float64)
            cur_vals = current_df[col].to_numpy(dtype=np.float64)
            psi = population_stability_index(ref_vals, cur_vals)
            ks = kolmogorov_smirnov_test(ref_vals, cur_vals)
            kl = kl_divergence(ref_vals, cur_vals)
            jsd = jensen_shannon_divergence(ref_vals, cur_vals)
            wass = wasserstein_distance_normalized(ref_vals, cur_vals)
            rows.append(
                {
                    "feature": col,
                    "kind": "numeric",
                    "psi": psi,
                    "ks_stat": ks["statistic"],
                    "p_value": ks["p_value"],
                    "kl_divergence": kl,
                    "js_divergence": jsd,
                    "wasserstein_norm": wass["normalized_distance"],
                    "drifted": bool(psi > self.psi_alert_threshold or ks["drifted"]),
                }
            )

        for col in self.categorical_features:
            if col not in current_df.columns or col not in self.reference_df.columns:
                continue
            chi = chi_squared_test(self.reference_df[col], current_df[col])
            rows.append(
                {
                    "feature": col,
                    "kind": "categorical",
                    "psi": 0.0,
                    "ks_stat": chi["statistic"],
                    "p_value": chi["p_value"],
                    "kl_divergence": 0.0,
                    "js_divergence": 0.0,
                    "wasserstein_norm": 0.0,
                    "drifted": chi["drifted"],
                }
            )

        feat_df = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
        drifted_feats = feat_df.loc[feat_df["psi"] > self.psi_alert_threshold, "feature"].tolist()
        max_psi = float(feat_df["psi"].max()) if not feat_df.empty else 0.0
        mean_psi = float(feat_df["psi"].mean()) if not feat_df.empty else 0.0
        psi_alert = max_psi > self.psi_alert_threshold

        perf: dict[str, float] = {}
        pr_delta = 0.0
        ece_delta = 0.0
        if y_true is not None and y_prob is not None and len(np.unique(y_true)) > 1:
            perf = evaluate_fraud_predictions(y_true, y_prob, threshold=threshold)
            pr_delta = float(perf["pr_auc"] - self.baseline_pr_auc)
            ece_delta = float(perf["ece"] - self.baseline_ece)

        perf_drop = pr_delta < -self.pr_auc_drop_alert
        retrain_rec = bool(psi_alert or perf_drop)
        summary = (
            f"max_psi={max_psi:.3f} ({len(drifted_feats)} features > {self.psi_alert_threshold}), "
            f"pr_auc_delta={pr_delta:+.3f}, retrain_recommended={retrain_rec}"
        )

        return DriftReport(
            feature_metrics=feat_df,
            drifted_features=drifted_feats,
            max_psi=max_psi,
            mean_psi=mean_psi,
            psi_alert=psi_alert,
            performance_metrics=perf,
            pr_auc_delta=pr_delta,
            calibration_ece_delta=ece_delta,
            retrain_recommended=retrain_rec,
            summary=summary,
        )

    @staticmethod
    def rolling_performance_series(
        df: pd.DataFrame,
        y_col: str = "is_fraud",
        prob_col: str = "pred_prob",
        timestamp_col: str = "timestamp",
        window_days: int = 7,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        """Compute daily rolling PR-AUC, Precision@K, and ECE trajectory."""
        work = df.copy()
        work[timestamp_col] = pd.to_datetime(work[timestamp_col], utc=True)
        work = work.sort_values(timestamp_col)
        days = sorted(work[timestamp_col].dt.floor("D").unique())

        records: list[dict[str, Any]] = []
        for day in days:
            start = day - pd.Timedelta(days=window_days - 1)
            win = work[(work[timestamp_col] >= start) & (work[timestamp_col] < day + pd.Timedelta(days=1))]
            if len(win) < 20 or win[y_col].nunique() < 2:
                continue
            m = evaluate_fraud_predictions(
                win[y_col].to_numpy(dtype=int),
                win[prob_col].to_numpy(dtype=float),
                threshold=threshold,
            )
            records.append(
                {
                    "date": day.isoformat(),
                    "pr_auc": m["pr_auc"],
                    "precision_at_k": m["precision_at_k"],
                    "precision_at_1pct_fpr": m["precision_at_1pct_fpr"],
                    "ece": m["ece"],
                    "cost_savings": m["cost_savings"],
                    "n_txns": len(win),
                }
            )
        return pd.DataFrame(records)
