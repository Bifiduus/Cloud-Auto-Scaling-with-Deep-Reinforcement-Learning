"""Learning controllers based on Deep Q-Networks."""
from __future__ import annotations
from typing import Any, Callable

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from agents.base import LearningPolicy
from agents.networks import QNetwork
from agents.replay_buffers import ReplayBuffer


class DQNPolicy(LearningPolicy):
    def __init__(
        self,
        action_dim: int,
        q_network_factory: Callable[[], QNetwork],
        learning_rate: float,
        batch_size: int,
        gamma: float,
        replay_capacity: int,
        target_update_freq: int,
        seed: int,
        device: torch.device = torch.device("cpu")
    ):
        # TODO: Q network, target network, optimizer, replay buffer.
        self.actions = np.arange(action_dim, dtype=np.int32)

        self.learning_rate = learning_rate
        self.batch_size = batch_size

        self.gamma = gamma
        assert target_update_freq > 0, f"Expected target_update_freq > 0, but got {target_update_freq}"
        self.target_update_freq = target_update_freq
        self.replay_capacity = replay_capacity

        self.seed = seed
        seed_sequence = np.random.SeedSequence(seed)
        agent_seed, replay_seed = tuple(
            [child.generate_state(1)[0] for child in seed_sequence.spawn(2)])
        self.rng = np.random.default_rng(agent_seed)

        self.replay_buffer = ReplayBuffer(
            capacity=replay_capacity,
            rng=np.random.default_rng(replay_seed))

        torch.manual_seed(seed)
        self.device = torch.device(device)
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        self.q_network = q_network_factory().to(self.device)
        self.target_network = q_network_factory().to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.requires_grad_(False)
        self.target_network.eval()

        self.optimizer = optim.RMSprop(
            self.q_network.parameters(),
            lr=learning_rate)

        self.learn_step = 0

        self.loss_fn = nn.SmoothL1Loss()  # nn.MSELoss()

    def reset(self, seed: int | None = None) -> None:
        seed_sequence = np.random.SeedSequence(
            self.seed if seed is None else seed
        )

        agent_seed, _ = [
            child.generate_state(1)[0]
            for child in seed_sequence.spawn(2)
        ]

        self.rng = np.random.default_rng(agent_seed)

    def act(self, observation: np.ndarray, info: dict,
            epsilon: float = 0.0, **kwargs) -> int:
        # TODO: epsilon-greedy action selection.
        assert 0.0 <= epsilon <= 1.0, f"Expected epsilon to be in [0, 1], but got {epsilon}"

        if self.rng.random() < epsilon:  # random exploration
            action = self.rng.choice(self.actions)
        else:  # follow policy
            with torch.no_grad():
                state_tensor = torch.as_tensor(
                    observation, dtype=torch.float32, device=self.device).unsqueeze(0)
                q_values = self.q_network(state_tensor).squeeze(0)

                best_q_value = torch.max(q_values)
                best_actions = torch.nonzero(
                    q_values == best_q_value, as_tuple=True)[0]
                action = self.rng.choice(best_actions.cpu().numpy())

        return int(action)

    def update(
            self, state: np.ndarray, action: int, reward: float,
            next_state: np.ndarray, terminated: bool, truncated: bool, **
            kwargs) -> Any:
        # TODO: store transition, sample minibatch, compute TD target,
        # detach target, optimize, periodically synchronize target network.
        # Document handling of time-limit truncation in the report.
        self.replay_buffer.push(
            state,
            action,
            reward,
            next_state,
            terminated,
            truncated
        )

        # Warm-up period
        if len(self.replay_buffer) < self.batch_size:
            return

        # Sample minibatch
        mini_batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, terminated_batch, truncated_batch = zip(
            *mini_batch)

        states = torch.as_tensor(
            np.stack(states),
            dtype=torch.float32,
            device=self.device
        )
        actions = torch.as_tensor(
            actions,
            dtype=torch.int64,
            device=self.device
        )
        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )
        next_states = torch.as_tensor(
            np.stack(next_states),
            dtype=torch.float32,
            device=self.device
        )
        terminated_tensor = torch.as_tensor(  # always False
            terminated_batch,
            dtype=torch.bool,
            device=self.device
        )

        # Compute TD targets
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q_values = next_q_values.max(dim=1).values
            targets = rewards + self.gamma * (
                ~terminated_tensor).float() * max_next_q_values

        # Compute current prediction
        q_values = self.q_network(states)
        predictions = torch.gather(
            q_values, 1, actions.unsqueeze(1)).squeeze(1)

        # Optimize Q-network
        loss = self.loss_fn(predictions, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_step += 1

        # Synchronize target network
        if self.learn_step % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def state_dict(self) -> dict:
        return {
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "learn_step": self.learn_step,
            "replay_buffer": self.replay_buffer.state_dict(),
            "agent_rng_state": self.rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
        }

    def load_state_dict(self, state_dict: dict):
        self.q_network.load_state_dict(state_dict["q_network"])
        self.target_network.load_state_dict(state_dict["target_network"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        self.learn_step = state_dict["learn_step"]

        self.replay_buffer.load_state_dict(state_dict["replay_buffer"])
        self.rng.bit_generator.state = state_dict["agent_rng_state"]
        torch.set_rng_state(state_dict["torch_rng_state"])
        if self.device.type == "cuda" and state_dict["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(state_dict["cuda_rng_state"])

    def save(self, path) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path) -> None:
        self.load_state_dict(
            torch.load(
                path,
                map_location=self.device,
                weights_only=False))
