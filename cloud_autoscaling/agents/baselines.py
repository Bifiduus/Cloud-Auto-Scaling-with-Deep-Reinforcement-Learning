"""Reference non-learning controllers. Students should design a stronger baseline."""
import numpy as np

from agents.base import Policy

# (upper, lower) thresholds of PersonalPolicy for each profile, found by
# scripts/tune_thresholds.py on the validation seeds.
PERSONAL_THRESHOLDS = {
    "daily": (1.0, 0.65),
    "volatile": (0.8, 0.6),
    "shifted_peak": (1.1, 0.65),
}


class PersonalPolicy(Policy):
    """Threshold controller on the mean demand of the last 3 steps, aware of pending servers.

    The thresholds tuned for the current profile are used unless given explicitly.
    """

    def __init__(self, env, upper: float | None = None, lower: float | None = None):
        tuned_upper, tuned_lower = PERSONAL_THRESHOLDS[env.cfg.scenario]
        self.env = env
        self.upper = tuned_upper if upper is None else upper
        self.lower = tuned_lower if lower is None else lower
        self.previous_demand = []

    def reset(self, seed: int | None = None) -> None:
        self.previous_demand = []

    def act(self, observation: np.ndarray, info: dict, **kwargs) -> int:
        cfg = self.env.cfg
        active, pending = info["active_servers"], info["pending_servers"]
        demand = info["arrivals"] + info["queue"]
        self.previous_demand.append(demand)
        if len(self.previous_demand) > 3:
            self.previous_demand.pop(0)

        recent_mean_demand = np.mean(self.previous_demand)

        capacity = (active + pending) * cfg.capacity_per_server

        if recent_mean_demand > self.upper * capacity and active + pending < cfg.max_servers:
            return 2

        if recent_mean_demand < self.lower * active * cfg.capacity_per_server and active > cfg.min_servers:
            return 0

        return 1


class FixedCapacityPolicy(Policy):
    def __init__(self, env, servers: int = 5):
        self.env = env
        self.servers = servers

    def act(self, observation: np.ndarray, info: dict, **kwargs) -> int:
        active = info["active_servers"]
        pending = info["pending_servers"]
        if active + pending < self.servers:
            return 2
        if active > self.servers:
            return 0
        return 1


class ThresholdPolicy(Policy):
    """Simple reactive policy with hysteresis; not an optimized controller."""

    def __init__(self, env, upper: float = 0.8, lower: float = 0.35):
        self.env = env
        self.upper = upper
        self.lower = lower

    def act(self, observation: np.ndarray, info: dict, **kwargs) -> int:
        cfg = self.env.cfg
        active, pending = info["active_servers"], info["pending_servers"]
        demand = info["arrivals"] + info["queue"]
        if demand > self.upper * active * cfg.capacity_per_server and active + pending < cfg.max_servers:
            return 2
        if demand < self.lower * active * cfg.capacity_per_server and active > cfg.min_servers:
            return 0
        return 1


class RandomPolicy(Policy):
    def __init__(self, seed: int = 123):
        self.initial_seed = seed
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self.initial_seed if seed is None else seed)

    def act(self, observation: np.ndarray, info: dict, **kwargs) -> int:
        return int(self.rng.integers(0, 3))
