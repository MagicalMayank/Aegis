"""Download IEEE-CIS, ULB Credit Card, and PaySim datasets using KAGGLE_API_TOKEN."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import httpx

KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"


def _download_zip(url: str, dest_dir: Path, token: str, label: str) -> bool:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{label}.zip"
    headers = {"Authorization": f"Bearer {token}"}

    print(f"Downloading {label} -> {dest_dir} ...")
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=120.0) as resp:
        if resp.status_code != 200:
            body = resp.read().decode("utf-8", errors="ignore")[:300]
            print(f"[SKIP] {label}: HTTP {resp.status_code} ({body})")
            return False
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
        print(f"Downloaded {downloaded / (1024 * 1024):.1f} MB (expected {total / (1024 * 1024):.1f} MB)")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    zip_path.unlink(missing_ok=True)
    print(f"Extracted {label} into {dest_dir}")
    return True


def main() -> None:
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set KAGGLE_API_TOKEN environment variable before running this script.")

    targets = [
        ("ulb", f"{KAGGLE_API_BASE}/datasets/download/mlg-ulb/creditcardfraud", Path("data/raw/ulb")),
        ("paysim", f"{KAGGLE_API_BASE}/datasets/download/ealaxi/paysim1", Path("data/raw/paysim")),
        (
            "ieee_cis_train_txn",
            f"{KAGGLE_API_BASE}/competitions/data/download/ieee-fraud-detection/train_transaction.csv",
            Path("data/raw/ieee-cis"),
        ),
        (
            "ieee_cis_train_id",
            f"{KAGGLE_API_BASE}/competitions/data/download/ieee-fraud-detection/train_identity.csv",
            Path("data/raw/ieee-cis"),
        ),
    ]

    for label, url, out_dir in targets:
        if out_dir.exists() and any(out_dir.glob("*.csv")) and label in ("ulb", "paysim"):
            print(f"[OK] {label} already present in {out_dir}")
            continue
        _download_zip(url, out_dir, token, label)


if __name__ == "__main__":
    main()
