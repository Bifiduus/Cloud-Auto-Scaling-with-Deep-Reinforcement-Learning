import tqdm
import copy

from agents.base import LearningPolicy
from environment.env import CloudAutoScalingEnv, ReducedObservationWrapper
from eval import evaluate_policy
from utils.seeding import VALIDATION_SEEDS

VAL_METRICS = ("reward", "cost", "drop_rate", "switches")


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

    eval_every = config["training"]["eval_every"]
    val_env = CloudAutoScalingEnv(env.cfg) if eval_every else None
    if val_env is not None and config["observation"] == "reduced":
        val_env = ReducedObservationWrapper(val_env)
    val_seeds = VALIDATION_SEEDS[env.cfg.scenario]

    for day in tqdm.tqdm(
        range(1, num_days + 1),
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

        row = {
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
            # every row has the val_* columns (empty when no validation that day)
            **{f"val_{m}": None for m in VAL_METRICS},
        }
        if eval_every and (day % eval_every == 0 or day == num_days):
            row.update(validate(policy, val_env, val_seeds))
        rows.append(row)

        # Option B: decay epsilon after each day
        epsilon = max(epsilon_end, epsilon * epsilon_decay_factor)

    if val_env is not None:
        val_env.close()

    return rows


def validate(policy: LearningPolicy, val_env, seeds: list[int]) -> dict:
    """Greedy evaluation on validation seeds, without side effects on training."""
    rng_state = copy.deepcopy(policy.rng.bit_generator.state)
    results = evaluate_policy(val_env, policy, seeds)  # epsilon=0, no update
    policy.rng.bit_generator.state = rng_state
    return {
        f"val_{m}": sum(r[m] for r in results) / len(results)
        for m in VAL_METRICS
    }
