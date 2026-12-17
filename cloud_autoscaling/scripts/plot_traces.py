"""Step-by-step traces of one evaluation day, on the same workload for both controllers.

Compares a DQN with a baseline, or with another DQN (--compare_dir, Part C).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running via `python scripts/plot_traces.py` from cloud_autoscaling/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd

from agents.baselines import FixedCapacityPolicy, PersonalPolicy, ThresholdPolicy
from agents.dqn import DQNPolicy
from agents.networks import MLPQNetwork
from environment.env import CloudAutoScalingEnv, CloudConfig, ReducedObservationWrapper
from utils.config import load_config
from utils.seeding import EVALUATION_SEEDS, TRAINING_SEEDS


def load_dqn(env, input_dir: Path, train_scenario: str, train_seed: int):
    """Return the name of the DQN, its environment (full or reduced observation) and the policy."""
    config = load_config(input_dir / "config.yaml")
    name, dqn = config["experiment"]["name"], config["dqn"]
    # configurations saved before this option existed use the full observation
    if config.get("observation", "full") == "reduced":
        env = ReducedObservationWrapper(env)
    action_dim = int(env.action_space.n)
    policy = DQNPolicy(
        action_dim=action_dim,
        q_network_factory=lambda: MLPQNetwork(
            observation_dim=env.observation_space.shape[0],
            action_dim=action_dim,
            hidden_dims=config["network"]["hidden_dims"]),
        learning_rate=dqn["learning_rate"],
        gamma=dqn["gamma"],
        batch_size=dqn["batch_size"],
        replay_capacity=dqn["replay_capacity"],
        target_update_freq=dqn["target_update_freq"],
        seed=train_seed,
    )
    policy.load(input_dir / f"{name}_seed{train_seed}_{train_scenario}.pt")
    return name, env, policy


def make_baseline(name: str, env: CloudAutoScalingEnv):
    if name == "personal":
        return PersonalPolicy(env)
    if name == "threshold":
        return ThresholdPolicy(env)
    return FixedCapacityPolicy(env, servers=5)


def rollout(env: CloudAutoScalingEnv, policy, seed: int) -> pd.DataFrame:
    """One greedy episode, one row per step (same protocol as evaluate_policy)."""
    policy.reset(seed=seed)
    obs, info = env.reset(seed=seed)
    rows, done = [], False
    while not done:
        step, demand = info["step"], info["arrivals"]  # demand served during this step
        action = policy.act(obs, info, epsilon=0.0)
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append({
            "step": step,
            "demand": demand,
            "action": action,
            "invalid_action": info["invalid_action"],
            "active": info["active_servers"],
            "pending": info["pending_servers"],
            "queue": info["queue"],
            "dropped": info["dropped"],
            "cost": info["cost"],
            "reward": reward,
        })
        done = terminated or truncated
    return pd.DataFrame(rows)


def plot_traces(traces: dict[str, pd.DataFrame], cfg: CloudConfig, title: str, out: Path) -> None:
    """One column per policy, same y-axis on each row."""
    fig, axes = plt.subplots(4, len(traces), figsize=(7 * len(traces), 7.5), sharex=True,
                             sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [3, 2, 2, 1]})
    for (name, tr), ax in zip(traces.items(), axes.T):
        hours = tr["step"] * 24 / cfg.horizon
        valid = tr[~tr["invalid_action"]]
        switches = int((valid["action"] != 1).sum())
        ax[0].set_title(f"{name}\nreward {tr['reward'].sum():.1f}, cost {tr['cost'].sum():.1f}, "
                        f"dropped {tr['dropped'].sum()}, switches {switches}", fontsize=10)

        ax[0].plot(hours, tr["demand"], color="C0", lw=1, label="demand")
        ax[0].step(hours, tr["active"] * cfg.capacity_per_server, where="post",
                   color="C1", lw=1.3, label="active capacity")
        ax[0].set_ylabel("requests / step")

        ax[1].fill_between(hours, tr["active"], step="post", color="C1", alpha=0.5, label="active")
        ax[1].fill_between(hours, tr["active"], tr["active"] + tr["pending"], step="post",
                           color="C3", alpha=0.8, lw=0, label="pending")
        ax[1].set_ylabel("servers")

        ax[2].plot(hours, tr["queue"], color="C4", lw=1, label="queue")
        ax[2].axhline(cfg.max_queue, color="k", ls="--", lw=1, label="max queue (drops above)")
        ax[2].set_ylabel("waiting requests")

        for action, color, label in ((2, "C2", "add"), (0, "C3", "remove")):
            steps = valid.loc[valid["action"] == action, "step"] * 24 / cfg.horizon
            ax[3].vlines(steps, 0, action - 1, color=color, lw=1, label=label)
        ax[3].axhline(0, color="k", lw=0.5)
        ax[3].set_yticks([-1, 0, 1], ["remove", "hold", "add"])
        ax[3].set_ylim(-1.2, 1.2)
        ax[3].set_xlabel("hour of the day")
        ax[3].set_xticks(range(0, 25, 4))
        for a in ax:
            a.grid(alpha=0.3)
    for row, loc in zip(axes, ("upper left", "upper left", "center")):
        row[0].legend(fontsize=8, loc=loc)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True,
                        help="folder of the trained DQN (config.yaml and .pt files)")
    parser.add_argument("--scenario", choices=list(EVALUATION_SEEDS), required=True,
                        help="scenario of the displayed day")
    parser.add_argument("--train_scenario", choices=list(EVALUATION_SEEDS), default=None,
                        help="scenario the DQN was trained on (default: --scenario)")
    parser.add_argument("--baseline", choices=["personal", "threshold", "fixed5"],
                        default="personal", help="ignored with --compare_dir")
    parser.add_argument("--compare_dir", type=Path, default=None,
                        help="folder of a second DQN, shown instead of the baseline")
    parser.add_argument("--train_seed", type=int, choices=TRAINING_SEEDS,
                        default=TRAINING_SEEDS[0], help="which trained DQN to show")
    parser.add_argument("--eval_seed", type=int, default=None,
                        help="workload seed (default: first evaluation seed of the scenario)")
    parser.add_argument("--output_dir", type=Path, default=None, help="default: --input_dir")
    args = parser.parse_args()

    s, seed = args.scenario, args.train_seed
    train_scenario = args.train_scenario or s
    eval_seed = EVALUATION_SEEDS[s][0] if args.eval_seed is None else args.eval_seed
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    env = CloudAutoScalingEnv(CloudConfig(scenario=s))
    name, dqn_env, dqn = load_dqn(env, args.input_dir, train_scenario, seed)
    traces = {name: rollout(dqn_env, dqn, eval_seed)}
    if args.compare_dir is None:
        other = args.baseline
        traces[other] = rollout(env, make_baseline(other, env), eval_seed)
    else:
        other, other_env, other_dqn = load_dqn(env, args.compare_dir, train_scenario, seed)
        if other == name:
            parser.error("the two DQNs have the same experiment name")
        traces[other] = rollout(other_env, other_dqn, eval_seed)

    stem = f"trace_{name}_vs_{other}_{train_scenario}_to_{s}_seed{seed}_{eval_seed}"
    pd.concat([tr.assign(policy=p) for p, tr in traces.items()]).to_csv(
        output_dir / f"{stem}.csv", index=False)
    plot_traces(traces, env.cfg,
                f"One day - {s}, evaluation seed {eval_seed} "
                f"(DQN trained on {train_scenario}, seed {seed})",
                output_dir / f"{stem}.png")
    env.close()


if __name__ == "__main__":
    main()
