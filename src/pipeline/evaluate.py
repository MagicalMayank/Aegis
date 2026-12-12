"""Temporal evaluation, calibration, cost-matrix optimization, and rolling CV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


@dataclass
class CostMatrix:
    """Financial cost/benefit assumptions per decision outcome (USD)."""

    tp_benefit: float = 500.0
    fp_cost: float = 15.0
    fn_cost: float = 500.0
    tn_benefit: float = 0.0
    analyst_review_minutes: float = 12.0

    def net_savings(self, tp: int, fp: int, fn: int) -> float:
        return (tp * self.tp_benefit) - (fp * self.fp_cost) - (fn * self.fn_cost)

    def expected_cost(self, tp: int, fp: int, fn: int) -> float:
        return (fp * self.fp_cost) + (fn * self.fn_cost) - (tp * self.tp_benefit)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, dict[str, list[float]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram coordinates."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    prob_true: list[float] = []
    prob_pred: list[float] = []
    bin_counts: list[int] = []
    n = len(y_true_arr)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob_arr >= lo) & (y_prob_arr <= hi)
        else:
            mask = (y_prob_arr >= lo) & (y_prob_arr < hi)
        cnt = int(np.sum(mask))
        bin_counts.append(cnt)
        if cnt > 0:
            avg_conf = float(np.mean(y_prob_arr[mask]))
            avg_acc = float(np.mean(y_true_arr[mask]))
            ece += (cnt / max(n, 1)) * abs(avg_acc - avg_conf)
            prob_true.append(avg_acc)
            prob_pred.append(avg_conf)
        else:
            mid = 0.5 * (lo + hi)
            prob_true.append(mid)
            prob_pred.append(mid)

    return float(ece), {
        "prob_true": prob_true,
        "prob_pred": prob_pred,
        "bin_counts": [float(c) for c in bin_counts],
    }


class ProbabilityCalibrator:
    """Post-hoc probability calibration via Platt scaling or Isotonic regression."""

    def __init__(self, method: Literal["isotonic", "platt"] = "isotonic") -> None:
        if method not in ("isotonic", "platt"):
            raise ValueError(f"Unsupported calibration method '{method}'")
        self.method = method
        self._isotonic: IsotonicRegression | None = None
        self._platt: LogisticRegression | None = None

    def fit(self, scores: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        s = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int)
        if self.method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(s, y)
            self._isotonic = iso
        else:
            logits = np.log(s / (1.0 - s)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(logits, y)
            self._platt = lr
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            if self._isotonic is None:
                raise RuntimeError("Calibrator not fitted")
            return np.clip(self._isotonic.transform(s), 0.0, 1.0)
        if self._platt is None:
            raise RuntimeError("Calibrator not fitted")
        logits = np.log(s / (1.0 - s)).reshape(-1, 1)
        return np.clip(self._platt.predict_proba(logits)[:, 1], 0.0, 1.0)


def precision_recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.01,
) -> tuple[float, float, float]:
    """Return (precision_at_fpr, recall_at_fpr, threshold_at_fpr) at target FPR cap."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_true_arr)) < 2:
        return 0.0, 0.0, 0.5

    fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        idx = 0
    else:
        idx = int(valid[-1])

    thr = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 1.0
    preds = (y_prob_arr >= thr).astype(int)
    tp = int(np.sum((preds == 1) & (y_true_arr == 1)))
    fp = int(np.sum((preds == 1) & (y_true_arr == 0)))
    precision = tp / max(tp + fp, 1)
    recall = float(tpr[idx])
    return float(precision), recall, thr


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int = 100) -> float:
    """Precision among top-K highest-scored transactions."""
    if len(y_true) == 0 or k <= 0:
        return 0.0
    top_idx = np.argsort(y_prob)[::-1][: min(k, len(y_prob))]
    return float(np.mean(np.asarray(y_true)[top_idx]))


def optimize_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_matrix: CostMatrix | None = None,
    min_thr: float = 0.01,
    max_thr: float = 0.99,
    step: float = 0.01,
) -> tuple[float, float]:
    """Sweep thresholds to minimize expected financial cost (maximize net savings)."""
    cm = cost_matrix or CostMatrix()
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=np.float64)

    thresholds = np.arange(min_thr, max_thr + step * 0.5, step)
    best_thr = 0.5
    best_savings = -float("inf")

    for thr in thresholds:
        preds = (y_p >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (y_t == 1)))
        fp = int(np.sum((preds == 1) & (y_t == 0)))
        fn = int(np.sum((preds == 0) & (y_t == 1)))
        savings = cm.net_savings(tp, fp, fn)
        if savings > best_savings:
            best_savings = savings
            best_thr = float(round(float(thr), 4))

    return best_thr, float(best_savings)


def evaluate_fraud_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    cost_matrix: CostMatrix | None = None,
    precision_k: int = 100,
) -> dict[str, float]:
    """Compute full fraud-detection metrics suite (excluding accuracy by design)."""
    cm = cost_matrix or CostMatrix()
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    preds = (y_p >= threshold).astype(int)

    has_both = len(np.unique(y_t)) > 1
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both else 0.5
    p_at_k = precision_at_k(y_t, y_p, k=precision_k)
    p_at_1pct, r_at_1pct, thr_1pct = precision_recall_at_fpr(y_t, y_p, max_fpr=0.01)

    tn, fp, fn, tp = confusion_matrix(y_t, preds, labels=[0, 1]).ravel()
    mcc = float(matthews_corrcoef(y_t, preds)) if has_both else 0.0
    f1 = float(f1_score(y_t, preds, zero_division=0))
    brier = float(brier_score_loss(y_t, y_p))
    ece, _ = expected_calibration_error(y_t, y_p)

    alert_precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    net_savings = cm.net_savings(int(tp), int(fp), int(fn))
    # Time saved vs naive manual review of top-flagged traffic or unprioritized queue
    non_flagged = int(tn + fn)
    inv_hours_saved = float((non_flagged * cm.analyst_review_minutes) / 60.0)

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision_at_k": p_at_k,
        "precision_at_1pct_fpr": p_at_1pct,
        "recall_at_1pct_fpr": r_at_1pct,
        "threshold_at_1pct_fpr": thr_1pct,
        "mcc": mcc,
        "f1": f1,
        "alert_precision": alert_precision,
        "recall": recall,
        "brier_score": brier,
        "ece": ece,
        "cost_savings": net_savings,
        "investigation_time_saved_hours": inv_hours_saved,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "threshold": float(threshold),
    }


def rolling_temporal_cv_splits(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    n_splits: int = 3,
    min_train_fraction: float = 0.5,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate expanding-window chronological CV folds (no future leakage)."""
    ordered = df.copy()
    ordered[timestamp_col] = pd.to_datetime(ordered[timestamp_col], utc=True)
    ordered = ordered.sort_values(timestamp_col).reset_index(drop=True)

    n = len(ordered)
    start_val = int(n * min_train_fraction)
    step = max(1, (n - start_val) // n_splits)

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_splits):
        train_end = start_val + k * step
        val_end = min(n, train_end + step) if k < n_splits - 1 else n
        if train_end <= 0 or val_end <= train_end:
            continue
        folds.append((ordered.iloc[:train_end].copy(), ordered.iloc[train_end:val_end].copy()))
    return folds
