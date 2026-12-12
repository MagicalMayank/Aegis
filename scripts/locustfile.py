"""Locust load test for AEGIS real-time & batch scoring SLAs."""

from __future__ import annotations

import random

from locust import HttpUser, between, task


class AegisApiUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task(4)
    def predict_single(self) -> None:
        self.client.post(
            "/api/v1/predict",
            json={
                "user_id": f"usr_{random.randint(0, 999):05d}",
                "merchant_id": f"m_{random.randint(0, 200):04d}",
                "merchant_category": random.choice(["electronics", "grocery", "digital_goods"]),
                "amount": round(random.uniform(10.0, 2500.0), 2),
                "is_card_present": 0,
                "include_explanation": False,
            },
        )

    @task(1)
    def predict_batch(self) -> None:
        batch = [
            {
                "user_id": f"usr_{random.randint(0, 999):05d}",
                "merchant_id": f"m_{random.randint(0, 200):04d}",
                "amount": round(random.uniform(15.0, 1500.0), 2),
            }
            for _ in range(100)
        ]
        self.client.post("/api/v1/predict/batch", json={"transactions": batch})
