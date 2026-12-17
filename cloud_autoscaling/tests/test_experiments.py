"""Tests for the DQN experiments (Parts B to D); execute with `python -m pytest -q`."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

import scripts.run_experiments as experiments
import scripts.plot_traces as traces
from agents.baselines import PERSONAL_THRESHOLDS, PersonalPolicy
from agents.dqn import DQNPolicy
from agents.networks import MLPQNetwork
from environment.env import CloudAutoScalingEnv, CloudConfig
from eval import evaluate_policy
from train import train_policy
from utils.config import load_config
from utils.seeding import EVALUATION_SEEDS, TRAINING_SEEDS, VALIDATION_SEEDS

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def make_dqn(gamma=0.99, batch_size=32):
    return DQNPolicy(
        action_dim=3,
        q_network_factory=lambda: MLPQNetwork(
            observation_dim=8, action_dim=3, hidden_dims=[16]),
        learning_rate=0.00025, gamma=gamma, batch_size=batch_size,
        replay_capacity=1000, target_update_freq=50, seed=0)


def one_day(switch_cost, seed=1000):
    """Same fixed actions, only the switch cost changes."""
    env = CloudAutoScalingEnv(CloudConfig(switch_cost=switch_cost))
    env.reset(seed=seed)
    rng = np.random.default_rng(0)
    total, switches, done = 0.0, 0, False
    while not done:
        action = int(rng.integers(3))
        _, reward, _, done, info = env.step(action)
        total += reward
        switches += int(action != 1 and not info["invalid_action"])
    return total, switches


# ---------- Configurations ----------

@pytest.mark.parametrize("name, section, key, value", [
    ("dqn_gamma05", "dqn", "gamma", 0.5),
    ("dqn_gamma09", "dqn", "gamma", 0.9),
    ("dqn_switch01", "training", "switch_cost", 0.1),
    ("dqn_switch03", "training", "switch_cost", 0.3),
])
def test_part_d_config_changes_one_factor(name, section, key, value):
    expected = copy.deepcopy(load_config(CONFIG_DIR / "dqn.yaml"))
    expected["experiment"]["name"] = name
    expected[section][key] = value
    assert load_config(CONFIG_DIR / f"{name}.yaml") == expected


def test_seeds_are_disjoint():
    groups = [TRAINING_SEEDS, *VALIDATION_SEEDS.values(), *EVALUATION_SEEDS.values()]
    seeds = [seed for group in groups for seed in group]
    assert len(seeds) == len(set(seeds))
    assert len(TRAINING_SEEDS) >= 3
    assert all(len(s) >= 10 for s in EVALUATION_SEEDS.values())


@pytest.mark.parametrize("scenario", list(EVALUATION_SEEDS))
def test_personal_uses_the_tuned_thresholds(scenario):
    env = CloudAutoScalingEnv(CloudConfig(scenario=scenario))
    policy = PersonalPolicy(env)
    assert (policy.upper, policy.lower) == PERSONAL_THRESHOLDS[scenario]
    policy = PersonalPolicy(env, upper=0.8, lower=0.35)
    assert (policy.upper, policy.lower) == (0.8, 0.35)


# ---------- Switch cost ----------

@pytest.mark.parametrize("config_name, train_cost", [
    ("dqn", 0.04), ("dqn_switch01", 0.1), ("dqn_switch03", 0.3)])
def test_switch_cost_is_used_for_training_only(monkeypatch, tmp_path, config_name, train_cost):
    seen = {"train": [], "eval": []}

    def fake_train(env, policy, seed, config):
        seen["train"].append(env.cfg.switch_cost)
        return [{"day": 1}]

    def fake_eval(env, policy, seeds):
        seen["eval"].append(env.cfg.switch_cost)
        return [{"seed": s} for s in seeds]

    monkeypatch.setattr(experiments, "train_policy", fake_train)
    monkeypatch.setattr(experiments, "evaluate_policy", fake_eval)
    config = load_config(CONFIG_DIR / f"{config_name}.yaml")
    experiments.run_dqn(CloudAutoScalingEnv(), "daily", config, tmp_path)

    assert seen["train"] == [train_cost] * len(TRAINING_SEEDS)
    assert seen["eval"] == [0.04] * len(TRAINING_SEEDS)


def test_switch_cost_only_changes_the_price_of_switches():
    reward_base, switches_base = one_day(0.04)
    reward_high, switches_high = one_day(0.3)
    assert switches_base == switches_high > 0
    assert reward_high == pytest.approx(reward_base - (0.3 - 0.04) * switches_base)


# ---------- DQN ----------

@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
@pytest.mark.parametrize("terminated, truncated", [(False, False), (False, True), (True, False)])
def test_td_target(gamma, terminated, truncated):
    """Bootstrap on truncation, not on termination, with the configured gamma."""
    policy = make_dqn(gamma=gamma, batch_size=1)
    state, next_state = np.full(8, 0.2, np.float32), np.full(8, 0.7, np.float32)
    with torch.no_grad():
        prediction = policy.q_network(torch.tensor(state)[None])[0, 2]
        bootstrap = policy.target_network(torch.tensor(next_state)[None]).max()
        target = -1.5 + (0.0 if terminated else gamma * bootstrap)
        expected = torch.nn.functional.smooth_l1_loss(prediction, torch.as_tensor(target))
    loss = policy.update(state, 2, -1.5, next_state, terminated, truncated)
    assert loss == pytest.approx(expected.item(), rel=1e-5)


def test_validation_does_not_change_training():
    results = []
    for eval_every in (0, 1):
        config = load_config(CONFIG_DIR / "dqn_test.yaml")
        config["training"].update(num_days=2, eval_every=eval_every)
        policy = make_dqn()
        train_policy(CloudAutoScalingEnv(), policy, 42, config)
        results.append(policy.q_network.state_dict())
    for name, weights in results[0].items():
        assert torch.equal(weights, results[1][name])


def test_saved_model_gives_the_same_evaluation(tmp_path):
    env = CloudAutoScalingEnv()
    policy, loaded = make_dqn(), make_dqn()
    with torch.no_grad():  # make the two agents different before loading
        for p in policy.q_network.parameters():
            p.add_(0.1 * torch.randn_like(p))
    policy.save(tmp_path / "model.pt")
    loaded.load(tmp_path / "model.pt")
    for name, weights in policy.q_network.state_dict().items():
        assert torch.equal(weights, loaded.q_network.state_dict()[name])
    assert evaluate_policy(env, policy, [1000]) == evaluate_policy(env, loaded, [1000])


# ---------- Rollout traces ----------

def test_trace_matches_the_evaluation():
    """The traces show the same episode as evaluate_policy."""
    env = CloudAutoScalingEnv()
    policy = PersonalPolicy(env)
    trace = traces.rollout(env, policy, 1000)
    expected = evaluate_policy(env, policy, [1000])[0]
    assert len(trace) == env.cfg.horizon
    assert trace["reward"].sum() == pytest.approx(expected["reward"])
    assert trace["cost"].sum() == pytest.approx(expected["cost"])
    assert trace["demand"].sum() == expected["arrivals"]
    assert trace["dropped"].sum() == expected["dropped"]
