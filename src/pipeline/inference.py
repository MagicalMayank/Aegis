"""Real-time & batch fraud inference service with FeatureStore and XAI integration."""

from __future__ import annotations

import gc
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.explain.natural_language import HistoricalFraudIndex, NaturalLanguageExplainer
from src.explain.shap_explainer import SHAPExplainer
from src.features.pipeline import FeaturePipeline
from src.features.store import FeatureStore
from src.models.base import BaseFraudModel


class TransactionNotFoundError(LookupError):
    """Raised when a requested transaction_id cannot be located."""


def risk_level_from_prob(prob: float) -> str:
    if prob >= 0.80:
        return "CRITICAL"
    if prob >= 0.55:
        return "HIGH"
    if prob >= 0.25:
        return "MEDIUM"
    return "LOW"


class InferenceService:
    """Loads champion model, FeatureStore, and explainers for sub-100ms scoring."""

    def __init__(
        self,
        model_dir: str | Path = "artifacts/models/champion",
        feature_config_path: str | Path = "configs/feature_config.yaml",
        raw_sample_path: str | Path = "data/synthetic/transactions_baseline.parquet",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.feature_config_path = Path(feature_config_path)
        self.raw_sample_path = Path(raw_sample_path)

        self.model: BaseFraudModel | None = None
        self.calibrator: Any = None
        self.model_version: str = "uninitialized"
        self.threshold: float = 0.50
        self.feature_columns: list[str] = []
        self.test_metrics: dict[str, float] = {}

        self.feature_store = FeatureStore.from_config(self.feature_config_path, use_memory_fallback=True)
        self.feature_pipeline = FeaturePipeline()
        self.shap_explainer: SHAPExplainer | None = None
        self.nl_explainer: NaturalLanguageExplainer | None = None
        self.fraud_index: HistoricalFraudIndex | None = None
        self.cf_explainer: Any = None

        self.reference_features: pd.DataFrame = pd.DataFrame()
        self.recent_transactions: pd.DataFrame = pd.DataFrame()
        self._loaded = False

    def load(self) -> None:
        """Load champion model artifacts, warm FeaturePipeline, and initialize explainers."""
        if self._loaded:
            return

        meta_path = self.model_dir / "metadata.json"
        model_path = self.model_dir / "model.joblib"
        cal_path = self.model_dir / "calibrator.joblib"

        if meta_path.exists() and model_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.model = joblib.load(model_path)
            self.calibrator = joblib.load(cal_path) if cal_path.exists() else None
            self.model_version = str(meta.get("model_name", "champion"))
            self.threshold = float(meta.get("threshold", 0.5))
            self.feature_columns = list(meta.get("feature_columns", []))
            self.test_metrics = dict(meta.get("test_metrics", {}))

        # Load recent offline features + raw sample to fit online FeaturePipeline & graph
        startup_rows = int(os.environ.get("AEGIS_STARTUP_ROWS", "2000"))
        if self.raw_sample_path.exists():
            raw_tail = pd.read_parquet(self.raw_sample_path).tail(startup_rows).reset_index(drop=True)
            raw_tail["timestamp"] = pd.to_datetime(raw_tail["timestamp"], utc=True)
            self.recent_transactions = raw_tail
            feat_df = self.feature_pipeline.fit_transform(raw_tail)
            if not self.feature_columns:
                self.feature_columns = self.feature_pipeline.feature_columns
            self.reference_features = feat_df
            self.feature_store.sync_latest_entities_to_online(
                raw_tail, feat_df[self.feature_pipeline.feature_columns]
            )
            # Score recent transactions so Explorer/Monitor start populated
            if self.model is not None:
                raw_probs = self.model.predict_proba(feat_df[self.feature_columns])
                cal_probs = (
                    self.calibrator.transform(raw_probs) if self.calibrator is not None else raw_probs
                )
                self.recent_transactions["fraud_probability"] = np.round(cal_probs, 4)
                self.recent_transactions["risk_level"] = [
                    risk_level_from_prob(float(p)) for p in cal_probs
                ]
            gc.collect()
        else:
            # Minimal fallback if invoked before offline generation
            try:
                te_f = self.feature_store.get_offline_features(filename="test_features.parquet").tail(2000)
                self.reference_features = te_f
            except FileNotFoundError:
                pass

        if self.model is not None and self.feature_columns:
            self.shap_explainer = SHAPExplainer(self.model, self.feature_columns)
            if not self.reference_features.empty and "is_fraud" in self.reference_features.columns:
                fraud_rows = self.reference_features[self.reference_features["is_fraud"] == 1]
                self.fraud_index = HistoricalFraudIndex(self.feature_columns).fit(fraud_rows)
            self.nl_explainer = NaturalLanguageExplainer(self.fraud_index)

        self._loaded = True

    def _get_cf_explainer(self) -> Any:
        if self.cf_explainer is None and self.model is not None and not self.reference_features.empty:
            from src.explain.counterfactuals import CounterfactualExplainer

            self.cf_explainer = CounterfactualExplainer(
                model=self.model,
                reference_df=self.reference_features,
                feature_columns=self.feature_columns,
            )
        return self.cf_explainer

    def _build_feature_row(self, txn: dict[str, Any]) -> pd.DataFrame:
        online_ctx = self.feature_store.get_online_features(
            user_id=str(txn["user_id"]),
            merchant_id=str(txn["merchant_id"]),
            card_id=str(txn.get("card_id", "")) or None,
            device_id=str(txn.get("device_id", "")) or None,
        )
        if self.feature_pipeline._is_fitted:
            return self.feature_pipeline.build_online_features(txn, online_ctx)
        # Fallback zero-filled row if pipeline not fitted
        row = {col: float(online_ctx.get(col, txn.get(col, 0.0))) for col in self.feature_columns}
        return pd.DataFrame([row])

    def predict_one(
        self,
        txn: dict[str, Any],
        include_explanation: bool = True,
    ) -> dict[str, Any]:
        """Score a single transaction within the <100ms p99 SLA."""
        self.load()
        t0 = time.perf_counter()

        txn_id = str(txn.get("transaction_id") or f"txn_{uuid.uuid4().hex[:12]}")
        payload = {
            "transaction_id": txn_id,
            "timestamp": pd.Timestamp(txn.get("timestamp") or pd.Timestamp.utcnow()),
            "user_id": str(txn["user_id"]),
            "card_id": str(txn.get("card_id") or f"card_{txn['user_id']}"),
            "merchant_id": str(txn["merchant_id"]),
            "merchant_category": str(txn.get("merchant_category") or "ecommerce_retail"),
            "device_id": str(txn.get("device_id") or f"dev_{txn['user_id']}"),
            "ip_address": str(txn.get("ip_address") or "192.168.1.1"),
            "email_domain": str(txn.get("email_domain") or "gmail.com"),
            "amount": float(txn["amount"]),
            "latitude": float(txn.get("latitude", 40.7128)),
            "longitude": float(txn.get("longitude", -74.0060)),
            "payment_method": str(txn.get("payment_method") or "card_online"),
            "is_card_present": int(txn.get("is_card_present", 0)),
        }

        X_row = self._build_feature_row(payload)
        if self.model is not None:
            raw_prob = float(self.model.predict_proba(X_row)[0])
            prob = (
                float(self.calibrator.transform(np.array([raw_prob]))[0])
                if self.calibrator is not None
                else raw_prob
            )
        else:
            prob = float(np.clip(payload["amount"] / 5000.0, 0.01, 0.99))

        risk_level = risk_level_from_prob(prob)
        flagged = prob >= self.threshold

        nl_summary = f"Scored {prob:.1%} ({risk_level})."
        top_features: list[dict[str, Any]] = []
        if include_explanation and self.shap_explainer is not None:
            shap_res = self.shap_explainer.explain_transaction(X_row, probability=prob, top_k=5)
            top_features = shap_res["contributions"]
            if self.nl_explainer is not None:
                ctx = {**payload, **X_row.iloc[0].to_dict()}
                nl_summary = self.nl_explainer.generate(shap_res, ctx, top_k=3)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "transaction_id": txn_id,
            "fraud_probability": round(prob, 4),
            "risk_level": risk_level,
            "flagged": bool(flagged),
            "threshold": self.threshold,
            "explanation": nl_summary,
            "top_features": top_features,
            "model_version": self.model_version,
            "latency_ms": latency_ms,
        }

    def predict_batch(self, txns: list[dict[str, Any]]) -> dict[str, Any]:
        """Vectorized batch scoring supporting up to 10,000 transactions."""
        self.load()
        t0 = time.perf_counter()
        if not txns:
            return {"count": 0, "predictions": [], "latency_ms": 0.0}

        rows = []
        ids = []
        for item in txns:
            tid = str(item.get("transaction_id") or f"txn_{uuid.uuid4().hex[:12]}")
            ids.append(tid)
            rows.append(
                {
                    "transaction_id": tid,
                    "timestamp": pd.Timestamp(item.get("timestamp") or pd.Timestamp.utcnow()),
                    "user_id": str(item["user_id"]),
                    "card_id": str(item.get("card_id") or f"card_{item['user_id']}"),
                    "merchant_id": str(item["merchant_id"]),
                    "merchant_category": str(item.get("merchant_category") or "ecommerce_retail"),
                    "device_id": str(item.get("device_id") or f"dev_{item['user_id']}"),
                    "ip_address": str(item.get("ip_address") or "192.168.1.1"),
                    "email_domain": str(item.get("email_domain") or "gmail.com"),
                    "amount": float(item["amount"]),
                    "latitude": float(item.get("latitude", 40.7128)),
                    "longitude": float(item.get("longitude", -74.0060)),
                    "payment_method": str(item.get("payment_method") or "card_online"),
                    "is_card_present": int(item.get("is_card_present", 0)),
                }
            )
        batch_df = pd.DataFrame(rows)
        if self.feature_pipeline._is_fitted:
            feat_df = self.feature_pipeline.transform(batch_df)
            X_mat = feat_df[self.feature_columns]
        else:
            X_mat = pd.DataFrame(
                np.zeros((len(batch_df), len(self.feature_columns)), dtype=np.float32),
                columns=self.feature_columns,
            )

        if self.model is not None:
            raw_probs = self.model.predict_proba(X_mat)
            probs = (
                self.calibrator.transform(raw_probs) if self.calibrator is not None else raw_probs
            )
        else:
            probs = np.clip(batch_df["amount"].to_numpy() / 5000.0, 0.01, 0.99)

        preds = [
            {
                "transaction_id": tid,
                "fraud_probability": round(float(p), 4),
                "risk_level": risk_level_from_prob(float(p)),
                "flagged": bool(float(p) >= self.threshold),
                "model_version": self.model_version,
            }
            for tid, p in zip(ids, probs, strict=True)
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"count": len(preds), "predictions": preds, "latency_ms": latency_ms}

    def explain_by_transaction_id(
        self,
        transaction_id: str,
        include_counterfactuals: bool = False,
        fallback_record: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute full SHAP, NL narrative, similar frauds, and optional DiCE counterfactuals."""
        self.load()
        if not self.reference_features.empty:
            matches = self.reference_features[
                self.reference_features["transaction_id"].astype(str) == str(transaction_id)
            ]
            if not matches.empty:
                feat_row = matches.iloc[[0]]
                raw_match = self.recent_transactions[
                    self.recent_transactions["transaction_id"].astype(str) == str(transaction_id)
                ]
                return self._explain_feature_row(
                    feat_row, raw_match, include_counterfactuals=include_counterfactuals
                )

        if fallback_record is not None:
            normalized = {
                "transaction_id": str(transaction_id),
                "timestamp": fallback_record.get("timestamp") or pd.Timestamp.utcnow(),
                "user_id": str(fallback_record.get("user_id", "unknown")),
                "card_id": str(fallback_record.get("card_id") or f"card_{fallback_record.get('user_id', 'unknown')}"),
                "merchant_id": str(fallback_record.get("merchant_id", "unknown")),
                "merchant_category": str(fallback_record.get("merchant_category") or "ecommerce_retail"),
                "device_id": str(fallback_record.get("device_id") or f"dev_{fallback_record.get('user_id', 'unknown')}"),
                "ip_address": str(fallback_record.get("ip_address") or "192.168.1.1"),
                "email_domain": str(fallback_record.get("email_domain") or "gmail.com"),
                "amount": float(fallback_record.get("amount", 0.0)),
                "latitude": float(fallback_record.get("latitude", 40.7128)),
                "longitude": float(fallback_record.get("longitude", -74.0060)),
                "payment_method": str(fallback_record.get("payment_method") or "card_online"),
                "is_card_present": int(fallback_record.get("is_card_present", 0)),
            }
            X_row = self._build_feature_row(normalized)
            X_row["transaction_id"] = str(transaction_id)
            raw_df = pd.DataFrame([normalized])
            return self._explain_feature_row(
                X_row,
                raw_df,
                include_counterfactuals=include_counterfactuals,
                override_prob=float(fallback_record.get("fraud_probability", 0.05)),
            )

        raise TransactionNotFoundError(f"Transaction '{transaction_id}' not found")

    def explain_what_if(
        self,
        txn: dict[str, Any],
        include_counterfactuals: bool = True,
    ) -> dict[str, Any]:
        """Score + SHAP + NL + DiCE counterfactuals + sensitivity curve for What-If Simulator."""
        self.load()
        scored = self.predict_one(txn, include_explanation=True)
        payload = {
            "transaction_id": scored["transaction_id"],
            "timestamp": pd.Timestamp(txn.get("timestamp") or pd.Timestamp.utcnow()),
            "user_id": str(txn["user_id"]),
            "card_id": str(txn.get("card_id") or f"card_{txn['user_id']}"),
            "merchant_id": str(txn["merchant_id"]),
            "merchant_category": str(txn.get("merchant_category") or "ecommerce_retail"),
            "device_id": str(txn.get("device_id") or f"dev_{txn['user_id']}"),
            "ip_address": str(txn.get("ip_address") or "192.168.1.1"),
            "email_domain": str(txn.get("email_domain") or "gmail.com"),
            "amount": float(txn["amount"]),
            "latitude": float(txn.get("latitude", 40.7128)),
            "longitude": float(txn.get("longitude", -74.0060)),
            "payment_method": str(txn.get("payment_method") or "card_online"),
            "is_card_present": int(txn.get("is_card_present", 0)),
        }
        X_row = self._build_feature_row(payload)
        X_row["transaction_id"] = scored["transaction_id"]
        X_row["amount"] = payload["amount"]

        res = self._explain_feature_row(
            X_row,
            pd.DataFrame([payload]),
            include_counterfactuals=include_counterfactuals,
            override_prob=scored["fraud_probability"],
        )

        # Sensitivity sweep over amount (partial dependence style)
        amt_grid = np.linspace(10.0, max(2500.0, payload["amount"] * 2.0), 12)
        sweep_rows = []
        for a in amt_grid:
            mod = X_row[self.feature_columns].copy()
            if "amount" in mod.columns:
                mod["amount"] = float(a)
            if "log_amount" in mod.columns:
                mod["log_amount"] = float(np.log1p(a))
            if "amount_ratio_vs_30d" in mod.columns:
                base_avg = max(float(X_row.get("amount_avg_last_30d", pd.Series([50.0])).iloc[0]), 1.0)
                mod["amount_ratio_vs_30d"] = float(a / base_avg)
            p_raw = float(self.model.predict_proba(mod)[0]) if self.model is not None else 0.1
            p_cal = float(self.calibrator.transform(np.array([p_raw]))[0]) if self.calibrator is not None else p_raw
            sweep_rows.append({"amount": round(float(a), 2), "fraud_probability": round(p_cal, 4)})

        res["amount_sensitivity"] = sweep_rows
        return res

    def _explain_feature_row(
        self,
        feat_row: pd.DataFrame,
        raw_row: pd.DataFrame,
        include_counterfactuals: bool = False,
        override_prob: float | None = None,
    ) -> dict[str, Any]:
        X_only = feat_row[self.feature_columns]
        if override_prob is not None:
            prob = override_prob
        elif self.model is not None:
            raw_p = float(self.model.predict_proba(X_only)[0])
            prob = float(self.calibrator.transform(np.array([raw_p]))[0]) if self.calibrator else raw_p
        else:
            prob = 0.05

        shap_payload = (
            self.shap_explainer.explain_transaction(X_only, probability=prob, top_k=10)
            if self.shap_explainer is not None
            else {"base_value": 0.0, "prediction_prob": prob, "total_shap": 0.0, "contributions": []}
        )

        ctx_df = feat_row.copy()
        if not raw_row.empty and "amount" in raw_row.columns:
            ctx_df["amount"] = float(raw_row["amount"].iloc[0])

        nl_text = (
            self.nl_explainer.generate(shap_payload, ctx_df, top_k=3)
            if self.nl_explainer is not None
            else f"Scored at {prob:.1%}."
        )
        similar = (
            self.fraud_index.query_similar(X_only, k=5)
            if self.fraud_index is not None
            else {"similar_count": 0, "nearest_ids": []}
        )

        cf_res = None
        if include_counterfactuals:
            cf_exp = self._get_cf_explainer()
            if cf_exp is not None:
                cf_res = cf_exp.explain_counterfactuals(X_only, total_cfs=2, desired_class=0)

        return {
            "transaction_id": str(feat_row["transaction_id"].iloc[0])
            if "transaction_id" in feat_row.columns
            else "what_if",
            "fraud_probability": round(prob, 4),
            "risk_level": risk_level_from_prob(prob),
            "model_version": self.model_version,
            "natural_language_explanation": nl_text,
            "shap": shap_payload,
            "similar_historical_frauds": similar,
            "counterfactuals": cf_res,
        }
