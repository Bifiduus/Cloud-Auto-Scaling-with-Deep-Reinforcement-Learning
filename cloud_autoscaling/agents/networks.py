from collections.abc import Sequence
import torch.nn as nn


class MLPQNetwork(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()

        layers = []
        input_dim = observation_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)