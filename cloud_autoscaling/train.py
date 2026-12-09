import tqdm

from agents.base import LearningPolicy


def train_policy(
    env,
    policy: LearningPolicy,
    seed: int,
    config: dict,
) -> list[dict]:
    num_days = config["training"]["num_days"]

    rows = []
    epsilon = config["exploration"]["epsilon_start"]
    epsilon_end = config["exploration"]["epsilon_end"]
    epsilon_decay_factor = config["exploration"]["epsilon_decay_factor"]

    for day in tqdm.tqdm(
        range(1, num_days+1),
        desc="Training",
        unit="days",
        leave=True
    ):
        losses = []
        total_reward = 0.0
        switches = 0

        if day == 1:
            policy.reset(seed=seed)
            current_state, info = env.reset(seed=seed)
        else:
            current_state, info = env.reset()

        done = False
        time_step = 0
        while not done:
            action = policy.act(current_state, info, epsilon=epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            switches += int(action != 1 and not info["invalid_action"])
            
            loss = policy.update(current_state, action, reward, next_state, terminated, truncated)
            if loss is not None:
                losses.append(loss)

            # Option A: decay epsilon at each time step:
            # epsilon = max(config["exploration"]["epsilon_end"], epsilon * config["exploration"]["epsilon_decay_factor"])

            current_state = next_state
            time_step += 1

            if terminated or truncated:
                done = True
        

        rows.append({
            "train_seed": seed,
            "day": day,
            "reward": round(total_reward, 3),
            "cost": round(info["cumulative_cost"], 3),
            "drop_rate": round(
                info["cumulative_dropped"]
                / max(info["cumulative_arrivals"], 1),
                5,
            ),
            "dropped": info["cumulative_dropped"],
            "arrivals": info["cumulative_arrivals"],
            "switches": switches,
            "epsilon": epsilon,
            "mean_loss": (
                sum(losses) / len(losses) if losses else None
            ),
        })

        # Option B: decay epsilon after each day
        epsilon = max(epsilon_end, epsilon * epsilon_decay_factor)
    
    
    return rows