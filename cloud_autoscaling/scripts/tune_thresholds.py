"""Tune the two thresholds of PersonalPolicy for each profile.

Grid search on the validation seeds; only the best pair is run on the evaluation seeds.
The selected pairs are stored in PERSONAL_THRESHOLDS (agents/baselines.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running via `python scripts/tune_thresholds.py` from cloud_autoscaling/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from agents.baselines import PersonalPolicy
from environment.env import CloudAutoScalingEnv, CloudConfig
from eval import evaluate_policy
from utils.seeding import EVALUATION_SEEDS, VALIDATION_SEEDS

# upper: 0.60 to 1.30 (step 0.10), lower: 0.20 to 0.95 (step 0.05), lower < upper
GRID = [(u / 100, l / 100) for u in range(60, 131, 10) for l in range(20, 96, 5) if l < u]


def evaluate(env, upper: float, lower: float, seeds: list[int]) -> pd.DataFrame:
    return pd.DataFrame(evaluate_policy(env, PersonalPolicy(env, upper=upper, lower=lower), seeds))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for scenario in EVALUATION_SEEDS:
        env = CloudAutoScalingEnv(CloudConfig(scenario=scenario))
        start = time.perf_counter()
        scores = {pair: evaluate(env, *pair, VALIDATION_SEEDS[scenario])["reward"].mean()
                  for pair in GRID}
        seconds = time.perf_counter() - start
        upper, lower = max(scores, key=scores.get)

        rows = evaluate(env, upper, lower, EVALUATION_SEEDS[scenario])
        # split the reward: servers, queue and drops do not depend on the switch cost
        rows["servers"] = rows["cost"] - env.cfg.switch_cost * rows["switches"]
        rows["queue"] = (-rows["reward"] - rows["cost"]
                         - env.cfg.drop_penalty * rows["dropped"] / 100)
        rows.insert(0, "policy", "personal_tuned")
        rows.to_csv(args.output_dir / f"eval_personal_tuned_{scenario}.csv", index=False)

        metrics = rows[["reward", "cost", "servers", "queue", "drop_rate", "switches"]]
        print(f"\n{scenario}: upper={upper}, lower={lower} "
              f"({len(GRID)} pairs tested in {seconds:.0f} s)")
        print(pd.DataFrame({"mean": metrics.mean(), "std": metrics.std(ddof=0)}).T
              .round(5).to_string())
        env.close()


if __name__ == "__main__":
    main()
