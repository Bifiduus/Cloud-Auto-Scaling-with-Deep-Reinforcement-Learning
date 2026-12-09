from agents.baselines import Policy

# from agents.baselines import (
#     PersonalPolicy,
#     FixedCapacityPolicy,
#     ThresholdPolicy,
#     RandomPolicy,
# )

# def create_baseline_policies(env) -> dict[str, Policy]:
#     return {
#         "personal": PersonalPolicy(env),
#         "fixed5": FixedCapacityPolicy(env, servers=5),
#         "threshold": ThresholdPolicy(env),
#         "random": RandomPolicy(),
#     }
    

def evaluate_policy(
    env,
    policy: Policy,
    seeds: list[int],
) -> list[dict]:
    rows = []

    for seed in seeds:
        policy.reset(seed=seed)
        obs, info = env.reset(seed=seed)

        total_reward = 0.0
        switches = 0

        while True:
            action = policy.act(obs, info, epsilon=0.0)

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


