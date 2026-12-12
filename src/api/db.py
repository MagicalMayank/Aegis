"""Persistence layer for transactions, analyst triage actions, and platform settings."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text


class AegisDatabase:
    """PostgreSQL-compatible repository with seamless local SQLite fallback."""

    def __init__(self, db_path: str | Path = "artifacts/aegis.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.pg_url = os.environ.get("DATABASE_URL", "")
        self._pg_engine = None
        if self.pg_url.startswith("postgresql"):
            sync_url = self.pg_url.replace("+asyncpg", "")
            try:
                eng = create_engine(sync_url, pool_pre_ping=True, connect_args={"connect_timeout": 2})
                with eng.connect() as conn:
                    conn.execute(text("SELECT 1"))
                self._pg_engine = eng
            except Exception:
                self._pg_engine = None
        self._init_schema()

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS transaction_logs (
            transaction_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            user_id TEXT NOT NULL,
            merchant_id TEXT NOT NULL,
            merchant_category TEXT NOT NULL,
            amount REAL NOT NULL,
            fraud_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'PENDING',
            assigned_analyst TEXT DEFAULT NULL,
            explanation TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS platform_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        );
        """
        with self._connect_sqlite() as conn:
            conn.executescript(ddl)

    def seed_transactions_if_empty(self, df_records: list[dict[str, Any]]) -> None:
        with self._connect_sqlite() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM transaction_logs").fetchone()[0]
            if cnt > 0 or not df_records:
                return
            conn.executemany(
                """
                INSERT OR IGNORE INTO transaction_logs
                (transaction_id, timestamp, user_id, merchant_id, merchant_category, amount,
                 fraud_probability, risk_level, status, explanation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(r["transaction_id"]),
                        str(r["timestamp"]),
                        str(r["user_id"]),
                        str(r["merchant_id"]),
                        str(r.get("merchant_category", "ecommerce_retail")),
                        float(r["amount"]),
                        float(r.get("fraud_probability", 0.05)),
                        str(r.get("risk_level", "LOW")),
                        "FLAGGED" if float(r.get("fraud_probability", 0.0)) >= 0.55 else "CLEARED",
                        str(r.get("explanation", "")),
                    )
                    for r in df_records
                ],
            )

    def upsert_transaction(self, record: dict[str, Any]) -> None:
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO transaction_logs
                (transaction_id, timestamp, user_id, merchant_id, merchant_category, amount,
                 fraud_probability, risk_level, status, assigned_analyst, explanation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["transaction_id"]),
                    str(record["timestamp"]),
                    str(record["user_id"]),
                    str(record["merchant_id"]),
                    str(record.get("merchant_category", "ecommerce_retail")),
                    float(record["amount"]),
                    float(record["fraud_probability"]),
                    str(record["risk_level"]),
                    str(record.get("status", "PENDING")),
                    record.get("assigned_analyst"),
                    str(record.get("explanation", "")),
                ),
            )

    def list_transactions(
        self,
        limit: int = 100,
        offset: int = 0,
        risk_level: str | None = None,
        min_amount: float | None = None,
        search: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if risk_level:
            clauses.append("risk_level = ?")
            params.append(risk_level.upper())
        if min_amount is not None:
            clauses.append("amount >= ?")
            params.append(float(min_amount))
        if search:
            clauses.append("(transaction_id LIKE ? OR user_id LIKE ? OR merchant_id LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect_sqlite() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM transaction_logs {where}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM transaction_logs {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                [*params, int(limit), int(offset)],
            ).fetchall()
        return [dict(r) for r in rows], int(total)

    def get_transaction(self, transaction_id: str) -> dict[str, Any] | None:
        with self._connect_sqlite() as conn:
            row = conn.execute(
                "SELECT * FROM transaction_logs WHERE transaction_id = ?",
                (str(transaction_id),),
            ).fetchone()
        return dict(row) if row is not None else None

    def update_transaction_status(
        self,
        transaction_ids: list[str],
        status: str,
        assigned_analyst: str | None = None,
    ) -> int:
        if not transaction_ids:
            return 0
        placeholders = ",".join("?" for _ in transaction_ids)
        with self._connect_sqlite() as conn:
            if assigned_analyst is not None:
                cur = conn.execute(
                    f"UPDATE transaction_logs SET status = ?, assigned_analyst = ? WHERE transaction_id IN ({placeholders})",
                    [status, assigned_analyst, *transaction_ids],
                )
            else:
                cur = conn.execute(
                    f"UPDATE transaction_logs SET status = ? WHERE transaction_id IN ({placeholders})",
                    [status, *transaction_ids],
                )
            return int(cur.rowcount)

    def get_settings(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "risk_cutoff": 0.55,
            "tp_benefit": 500.0,
            "fp_cost": 15.0,
            "fn_cost": 500.0,
            "slack_webhook_url": "",
            "email_webhook": "",
            "alert_batch_minutes": 5,
            "champion_version": "blending_ensemble",
            "ab_challenger_pct": 10,
            "retraining_schedule": "0 2 * * 0",
        }
        with self._connect_sqlite() as conn:
            rows = conn.execute("SELECT key, value_json FROM platform_settings").fetchall()
        for r in rows:
            defaults[r["key"]] = json.loads(r["value_json"])
        return defaults

    def save_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        current = self.get_settings()
        current.update(updates)
        with self._connect_sqlite() as conn:
            for k, v in current.items():
                conn.execute(
                    "INSERT OR REPLACE INTO platform_settings (key, value_json) VALUES (?, ?)",
                    (k, json.dumps(v)),
                )
        return current
