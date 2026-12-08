import tqdm

from agents.dqn_agent import DQNAgent

def train_dqn(
    env,
    policy: DQNAgent,
    seed: int,
    config: dict,
) -> list[dict]:
    bar = tqdm.tqdm(
        range(1, config["training"]["num_days"]),
        desc="Training",
        unit="simulated days",
        leave=True
    )

    rows = []
    total_reward = 0.0
    switches = 0
    epsilon = config["exploration"]["epsilon_start"]
    for day in bar:
        if day == 1:
            # policy.reset(seed=seed)
            current_state, info = env.reset(seed=seed)
        else:
            current_state, info = env.reset()

        done = False
        time_step = 0
        while not done:
            action = policy.act(current_state, epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            switches += int(action != 1 and not info["invalid_action"])
            if time_step % config["training"]["eval_freq"] == 0:
                rows.append({
                    "seed": seed, "reward": round(total_reward, 3),
                    "cost": round(info["cumulative_cost"], 3),
                    "drop_rate": round(info["cumulative_dropped"] / max(info["cumulative_arrivals"], 1), 5),
                    "dropped": info["cumulative_dropped"],
                    "arrivals": info["cumulative_arrivals"], "switches": switches,
                    "day": day, "epsilon": epsilon
                })
            
            policy.update(current_state, action, reward, next_state, terminated, truncated)
            
            # Option A: decay epsilon at each time step:
            # epsilon = max(config["exploration"]["epsilon_end"], epsilon * config["exploration"]["epsilon_decay_factor"])

            current_state = next_state
            time_step += 1

            if terminated or truncated:
                done = True
        
        # Option B: decay epsilon after each day
        epsilon = max(config["exploration"]["epsilon_end"], epsilon * config["exploration"]["epsilon_decay_factor"])

    return rows