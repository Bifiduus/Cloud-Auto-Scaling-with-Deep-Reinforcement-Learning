from pathlib import Path
import sys

# Allow running via `python scripts/inspect_env.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from environment import CloudAutoScalingEnv, CloudConfig  # noqa: E402

def main():
    actions = [0, 0, 0, 1, 2, 2, 1, 1, 2, 0, 1, 1, 1, 2, 1, 1]

    env = CloudAutoScalingEnv(CloudConfig(scenario="daily"), render_mode="ansi")
    obs, info = env.reset(seed=42)
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        print(env.render(), reward)
        if terminated or truncated:
            break
    env.close()

if __name__ == "__main__":
    main()