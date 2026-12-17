"""Run baselines and/or DQN (train, save, evaluate) on one scenario with matched seeds"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from gymnasium import spaces

# Allow running via `python scripts/run_experiments.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from environment.env import CloudAutoScalingEnv, CloudConfig, ReducedObservationWrapper
from train import train_policy
from eval import evaluate_policy
from agents.baselines import PersonalPolicy, FixedCapacityPolicy, ThresholdPolicy, RandomPolicy
from agents.dqn import DQNPolicy
from agents.networks import MLPQNetwork
from utils.config import load_config, save_config
from utils.seeding import TRAINING_SEEDS, EVALUATION_SEEDS


def save_csv(rows: list[dict], output_file: Path):
    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_baselines(env, scenario: str, output_dir: Path):
    rows = []
    for name, policy in [
        ("personal", PersonalPolicy(env)),
        ("fixed5", FixedCapacityPolicy(env, servers=5)),
        ("threshold", ThresholdPolicy(env)),
        ("random", RandomPolicy(seed=2026)),
    ]:
        results = [
            {"policy": name, "scenario": scenario, **row}
            for row in evaluate_policy(env, policy, EVALUATION_SEEDS[scenario])
        ]
        save_csv(results, output_dir / f"eval_{name}_{scenario}.csv")

        rows.extend(results)

    save_csv(rows, output_dir / f"eval_baselines_{scenario}.csv")


def run_dqn(env, scenario: str, config: dict, output_dir: Path,
            load_dir: Path | None = None, train_scenario: str | None = None):
    name = config["experiment"]["name"]

    # Part D: optional switch cost used for training only. The evaluation
    # environment always keeps the default reward weights.
    switch_cost = config["training"].get("switch_cost", env.cfg.switch_cost)
    train_env = CloudAutoScalingEnv(replace(env.cfg, switch_cost=switch_cost))

    if config["observation"] == "full":
        pass
    elif config["observation"] == "reduced":
        env = ReducedObservationWrapper(env)
        train_env = ReducedObservationWrapper(train_env)
    else:
        raise ValueError(f"Unsupported observation mode: {config['observation']}")

    assert isinstance(env.action_space, spaces.Discrete)
    action_dim = env.action_space.n

    assert isinstance(env.observation_space, spaces.Box) and env.observation_space.shape is not None
    observation_dim = env.observation_space.shape[0]

    if config["network"]["type"] == "mlp":
        def q_network_factory(): return MLPQNetwork(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=config["network"]["hidden_dims"],
        )
    else:
        raise ValueError(f"Unsupported network type: {config['network']['type']}")

    train_rows = []
    eval_rows = []
    for seed in TRAINING_SEEDS:
        policy = DQNPolicy(
            action_dim=action_dim,
            q_network_factory=q_network_factory,
            learning_rate=config["dqn"]["learning_rate"],
            gamma=config["dqn"]["gamma"],
            batch_size=config["dqn"]["batch_size"],
            replay_capacity=config["dqn"]["replay_capacity"],
            target_update_freq=config["dqn"]["target_update_freq"],
            seed=seed
        )

        model_file = f"{name}_seed{seed}_{scenario}.pt"
        if load_dir is not None:
            model_file = f"{name}_seed{seed}_{train_scenario or scenario}.pt"
            print(f"Loading the model from {model_file}")
            policy.load(load_dir / model_file)
        else:
            train_results = [
                {
                    "policy": name,
                    "scenario": scenario,
                    "train_seed": seed,
                    **row,
                }
                for row in train_policy(train_env, policy, seed, config)
            ]
            save_csv(train_results, output_dir /
                     f"train_{name}_seed{seed}_{scenario}.csv")
            train_rows.extend(train_results)
            policy.save(output_dir / f"{name}_seed{seed}_{scenario}.pt")

        eval_results = [
            {
                "policy": name,
                "scenario": scenario,
                "train_seed": seed,
                **row,
            }
            for row in evaluate_policy(env, policy, EVALUATION_SEEDS[scenario])
        ]
        save_csv(eval_results, output_dir /
                 f"eval_{name}_seed{seed}_{scenario}.csv")
        eval_rows.extend(eval_results)

    if train_rows:
        save_csv(train_rows, output_dir / f"train_{name}_{scenario}.csv")
    save_csv(eval_rows, output_dir / f"eval_{name}_{scenario}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["all", "baselines", "dqn"],
        required=True
    )
    parser.add_argument(
        "--scenario",
        choices=["daily", "volatile", "shifted_peak"],
        required=True
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--load_dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--train_scenario",
        choices=["daily", "volatile", "shifted_peak"],
        default=None,
        help="scenario the loaded models were trained on (default: --scenario)",
    )
    args = parser.parse_args()

    method = args.method
    scenario = args.scenario
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    env = CloudAutoScalingEnv(
        CloudConfig(
            scenario=scenario
        )
    )

    try:
        if method in ("baselines", "all"):
            run_baselines(env, scenario, output_dir)

        if method in ("dqn", "all"):
            if args.config is None:
                parser.error("--config is required for methods 'dqn' or 'all'")

            config = load_config(args.config)
            run_dqn(env, scenario, config, output_dir, args.load_dir, args.train_scenario)
            save_config(config, output_dir / "config.yaml")

    finally:
        env.close()


if __name__ == "__main__":
    main()
