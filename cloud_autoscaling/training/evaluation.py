from agents.baseline_agents import (
    Policy,
    PersonalPolicy,
    FixedCapacityPolicy,
    ThresholdPolicy,
    RandomPolicy,
)
from agents.dqn_agent import DQNAgent


def create_baseline_policies(env) -> dict[str, Policy]:
    return {
        "personal": PersonalPolicy(env),
        "fixed5": FixedCapacityPolicy(env, servers=5),
        "threshold": ThresholdPolicy(env),
        "random": RandomPolicy(),
    }
    

def rollout_dqn(
    env,
    policy: DQNAgent,
    seeds: list[int],
) -> list[dict]:

    rows = []

    for seed in seeds:
        # policy.reset(seed=seed)
        obs, info = env.reset(seed=seed)

        total_reward = 0.0
        switches = 0

        while True:
            action = policy.act(obs, epsilon=0.0)

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            switches += int(
                action != 1 and not info["invalid_action"]
            )

            if terminated or truncated:
                break

        rows.append({
            "seed": seed,
            "reward": total_reward,
            "cost": info["cumulative_cost"],
            "drop_rate": (
                info["cumulative_dropped"]
                / max(info["cumulative_arrivals"], 1)
            ),
            "dropped": info["cumulative_dropped"],
            "arrivals": info["cumulative_arrivals"],
            "switches": switches,
        })

    return rows


