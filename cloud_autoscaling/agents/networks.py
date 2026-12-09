from abc import ABC, abstractmethod
from collections.abc import Sequence
import torch
import torch.nn as nn


class QNetwork(nn.Module, ABC):
    def __init__(self, observation_dim: int, action_dim: int):
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim


    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...


class MLPQNetwork(QNetwork):
    def __init__(self, observation_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__(observation_dim, action_dim)

        layers = []
        input_dim = self.observation_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, self.action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)