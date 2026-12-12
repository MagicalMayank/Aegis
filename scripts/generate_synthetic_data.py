"""CLI to generate baseline and drifted synthetic transaction datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.generators import DriftType, SyntheticConfig, SyntheticFraudGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate AEGIS synthetic fraud datasets.")
    parser.add_argument("--days", type=int, default=90, help="Number of simulated days.")
    parser.add_argument("--txns-per-day", type=int, default=1500, help="Average daily transactions.")
    parser.add_argument("--fraud-rate", type=float, default=0.015, help="Fraud rate in [0.001, 0.05].")
    parser.add_argument(
        "--drift-type",
        type=str,
        default="none",
        choices=[d.value for d in DriftType],
        help="Drift regime to inject.",
    )
    parser.add_argument("--drift-magnitude", type=float, default=0.5, help="Drift intensity in [0, 1].")
    parser.add_argument("--drift-start-day", type=int, default=45, help="Day index when drift starts.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic/transactions_baseline.parquet"),
        help="Output Parquet path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SyntheticConfig(
        n_days=args.days,
        txns_per_day=args.txns_per_day,
        fraud_rate=args.fraud_rate,
        drift_type=DriftType(args.drift_type),
        drift_magnitude=args.drift_magnitude,
        drift_start_day=args.drift_start_day,
        seed=args.seed,
    )
    gen = SyntheticFraudGenerator(cfg)
    df = gen.generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(
        f"Saved {len(df):,} transactions ({int(df['is_fraud'].sum()):,} fraud, "
        f"{df['is_fraud'].mean():.2%}) to {args.output}"
    )


if __name__ == "__main__":
    main()
