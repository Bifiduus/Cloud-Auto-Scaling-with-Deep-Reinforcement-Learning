"""Evaluate baseline policies using shared evaluation logic."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
import numpy as np

# Allow running via `python scripts/evaluate.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.dqn_agent import DQNAgent
from environment import CloudAutoScalingEnv, CloudConfig
from training.trainer import train_dqn
from training.evaluation import (
    create_baseline_policies,
    rollout_dqn,
)
from utils.seeding import EVALUATION_SEEDS, TRAINING_SEEDS
from utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
    )
    parser.add_argument(
        "--output",
        type=Path,
    )
    args = parser.parse_args()

    config = load_config(args.config)

    name = config["experiment"]["name"]
    scenario = config["experiment"]["scenario"]

    seeds = EVALUATION_SEEDS[scenario]
    
    output_dir = args.output or Path(f"results/{name}")
    output_file =  output_dir / "results.csv"
    
    env = CloudAutoScalingEnv(CloudConfig(scenario=scenario))

    try:
        rows = []
        for seed in TRAINING_SEEDS:
            seed_sequence = np.random.SeedSequence(
                seed
            )

            agent_seed, replay_seed = tuple([child.generate_state(1)[0] for child in seed_sequence.spawn(2)])

            policy = DQNAgent(
                observation_dim=config["network"]["observation_dim"],
                action_dim=config["network"]["action_dim"],
                hidden_dims=config["network"]["hidden_dims"],
                learning_rate=config["dqn"]["learning_rate"],
                gamma=config["dqn"]["gamma"],
                batch_size=config["dqn"]["batch_size"],
                replay_capacity=config["dqn"]["replay_capacity"],
                target_update_freq=config["dqn"]["target_update_freq"],
                agent_rng=np.random.default_rng(agent_seed),
                replay_rng=np.random.default_rng(replay_seed),
            )

            training_results = train_dqn(
                env,
                policy,
                seed,
                config
            )    

            results = rollout_dqn(
                env=env,
                policy=policy,
                seeds=seeds,
            )
            rows.extend(results)

        # Write results
        output_dir.mkdir(parents=True, exist_ok=True)

        with output_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        for row in rows:
            print(row)

        print(f"Saved results to {output_file}")

        save_config(config, output_dir)

    finally:
        env.close()


if __name__ == "__main__":
    main()