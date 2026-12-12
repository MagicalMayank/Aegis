"""CLI entrypoint to train, calibrate, evaluate, and log AEGIS fraud models."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline.train import load_offline_splits_from_store, train_and_evaluate_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AEGIS fraud detection model suite.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of model names to train (defaults to full suite).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Directory for saved champion model and benchmark CSV.",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced tree/epoch counts for quick smoke runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df, val_df, test_df = load_offline_splits_from_store()
    results_df, champion = train_and_evaluate_suite(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        model_names=args.models,
        output_dir=args.output_dir,
        enable_mlflow=not args.no_mlflow,
        fast_mode=args.fast,
    )
    cols = [
        "model",
        "tier",
        "pr_auc",
        "roc_auc",
        "precision_at_1pct_fpr",
        "recall_at_1pct_fpr",
        "ece",
        "cost_savings",
        "train_sec",
    ]
    print("\n=== AEGIS Temporal Test Benchmark ===")
    print(results_df[cols].to_string(index=False))
    print(f"\nChampion: {champion.model_name} (threshold={champion.threshold:.2f})")


if __name__ == "__main__":
    main()
