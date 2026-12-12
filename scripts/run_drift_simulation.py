"""CLI to run concept drift simulations & compare adaptation strategies."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.drift.simulators import ConceptDriftSimulator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AEGIS concept drift simulation suite.")
    parser.add_argument("--scenario", choices=["sudden", "gradual", "adversarial", "all"], default="all")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--txns-per-day", type=int, default=350)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/drift/adaptation_benchmark.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim = ConceptDriftSimulator(txns_per_day=args.txns_per_day, seed=42)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    if args.scenario in ("sudden", "all"):
        print("\n=== Sudden Drift (90d, drift_day=45) ===")
        df_s = sim.compare_adaptation_strategies(
            scenario="sudden",
            days=args.days,
            drift_day=args.days // 2,
            enable_mlflow=not args.no_mlflow,
        )
        print(df_s.to_string(index=False))
        frames.append(df_s)

    if args.scenario in ("gradual", "all"):
        print("\n=== Gradual Drift (90d) ===")
        df_g = sim.compare_adaptation_strategies(
            scenario="gradual",
            days=args.days,
            drift_day=max(15, args.days // 3),
            enable_mlflow=not args.no_mlflow,
        )
        print(df_g.to_string(index=False))
        frames.append(df_g)

    if args.scenario in ("adversarial", "all"):
        print("\n=== Adversarial Drift (30d, partial_fit) ===")
        adv = sim.simulate_adversarial_drift(days=30)
        print(
            f"baseline_pr_auc={adv.baseline_pr_auc:.4f}, "
            f"post_adapt_pr_auc={adv.post_adaptation_pr_auc:.4f}, "
            f"mean_attack_success={adv.extra['mean_attack_success_rate']:.3f}"
        )

    if frames:
        import pandas as pd

        pd.concat(frames, ignore_index=True).to_csv(args.output, index=False)
        print(f"\nSaved drift adaptation benchmark to {args.output}")


if __name__ == "__main__":
    main()
