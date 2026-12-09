import copy
from collections import deque
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.buffer: deque = deque(maxlen=capacity)
        self.rng: np.random.Generator = rng

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        truncated: bool
    ) -> None:
        self.buffer.append((state, action, reward, next_state, terminated, truncated))

    def sample(self, batch_size: int) -> list[tuple]:
        assert batch_size > 0, f"batch_size has to be positive, but was {batch_size}"
        if len(self.buffer) < batch_size:
            raise ValueError(f"batch_size is {batch_size}, but buffer contains only {len(self.buffer)} elements.")

        indices: np.ndarray = self.rng.choice(
            len(self.buffer),
            size=batch_size,
            replace=False
        )

        return [self.buffer[i] for i in indices]

    def __len__(self) -> int:
        return len(self.buffer)

    def state_dict(self) -> dict:
        return {
            "buffer": copy.deepcopy(self.buffer),
            "capacity": self.buffer.maxlen,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.buffer = deque(
            copy.deepcopy(state_dict["buffer"]),
            maxlen=state_dict["capacity"]
        )
        self.rng.bit_generator.state = state_dict["rng_state"]


class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int,
        rng: np.random.Generator,
        alpha: float
    ) -> None:
        self.capacity: int = capacity
        self.rng: np.random.Generator = rng
        self.buffer: list[tuple] = []
        self.pos: int = 0
        self.priorities: np.ndarray = np.zeros((capacity,), dtype=np.float32)
        self.alpha: float = alpha

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        truncated: bool
    ) -> None:
        max_priority = self.priorities[:len(self.buffer)].max() if self.buffer else 1.0

        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, terminated, truncated))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, terminated, truncated)

        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(
        self,
        batch_size: int,
        beta: float
    ) -> tuple[list[tuple], np.ndarray, np.ndarray]:
        assert batch_size > 0, f"batch_size has to be positive, but was {batch_size}"
        if len(self.buffer) < batch_size:
            raise ValueError(f"batch_size is {batch_size}, but buffer contains only {len(self.buffer)} elements.")

        prios = self.priorities[:len(self.buffer)].astype(np.float64)

        probs = prios ** self.alpha
        probs /= probs.sum()

        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=True, p=probs)
        samples = [self.buffer[idx] for idx in indices]

        weights = (probs[indices] * len(self.buffer)) ** (-beta)
        weights /= weights.max()

        return samples, indices, weights

    def update_priorities(
        self,
        batch_indices: np.ndarray,
        batch_priorities: np.ndarray
    ) -> None:
        # Old version: maybe repeated indices can occur so that the indexing assignment with duplicate indices does not guarantee that the largest priority wins.
        # self.priorities[batch_indices] = batch_priorities + 1e-6
        
        for idx in np.unique(batch_indices):
            priority = batch_priorities[batch_indices == idx].max()
            self.priorities[idx] = priority + 1e-6        

    def __len__(self) -> int:
        return len(self.buffer)

    def state_dict(self) -> dict:
        return {
            "buffer": copy.deepcopy(self.buffer),
            "capacity": self.capacity,
            "priorities": self.priorities.copy(),
            "pos": self.pos,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "alpha": self.alpha,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.buffer = copy.deepcopy(state_dict["buffer"])
        self.capacity = state_dict["capacity"]
        self.priorities = state_dict["priorities"].copy()
        self.pos = state_dict["pos"]
        self.rng.bit_generator.state = copy.deepcopy(
            state_dict["rng_state"]
        )
        self.alpha = state_dict["alpha"]
