from abc import ABC, abstractmethod
from typing import Any
import numpy as np

class Policy(ABC):
    def reset(self, seed: int | None = None) -> None:
        """Reset policy state and initialize its RNG."""
        pass

    @abstractmethod
    def act(self, observation: np.ndarray, info: dict, **kwargs) -> int:
        """Choose an action given the observation and optional info."""
        ...


class LearningPolicy(Policy):
    @abstractmethod
    def update(self, *args, **kwargs) -> Any:
        ...
