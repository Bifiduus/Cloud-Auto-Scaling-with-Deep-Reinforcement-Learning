"""Student work: implement DQN + replay + target network here.

Do not import or use the simulator's internal hidden variables during action
selection. `observation` is the agent's input; `info` is for diagnostics only.
"""
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .replay_buffers import ReplayBuffer
from .networks import MLPQNetwork


class DQNAgent:
    def __init__(
        self, 
        observation_dim: int, 
        action_dim: int, 
        hidden_dims: Sequence[int],
        learning_rate: float,
        gamma: float,
        batch_size: int,
        replay_capacity: int,
        target_update_freq: int,
        agent_rng: np.random.Generator,
        replay_rng: np.random.Generator,
        device: torch.device = torch.device("cpu")
    ):
        # TODO: Q network, target network, optimizer, replay buffer.
        self.gamma = gamma
        self.actions: Sequence[int] = np.arange(action_dim)

        self.batch_size = batch_size
        
        assert target_update_freq > 0, f"Expected target_update_freq > 0, but got {target_update_freq}"
        self.target_update_freq = target_update_freq
        self.learn_step = 0

        self.device = torch.device(device)

        self.q_network = MLPQNetwork(observation_dim, action_dim, hidden_dims).to(self.device)
        self.target_network = MLPQNetwork(observation_dim, action_dim, hidden_dims).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.requires_grad_(False)
        self.target_network.eval()

        self.optimizer = optim.RMSprop(self.q_network.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss() # nn.MSELoss()

        self.replay_buffer = ReplayBuffer(capacity=replay_capacity, rng=replay_rng)

        self.rng = agent_rng

    def act(self, observation, epsilon: float = 0.0) -> int:
        # TODO: epsilon-greedy action selection.
        assert 0.0 <= epsilon <= 1.0, f"Expected epsilon to be in [0, 1], but got {epsilon}"

        if self.rng.random() < epsilon:  # random exploration
            action = self.rng.choice(self.actions)
        else:  # follow policy
            with torch.no_grad():
                state_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
                q_values = self.q_network(state_tensor).squeeze(0)
                
                best_q_value = torch.max(q_values)
                best_actions = torch.nonzero(q_values == best_q_value, as_tuple=True)[0]
                action = self.rng.choice(best_actions.cpu().numpy())

        return int(action)


    def update(self, state, action, reward, next_state, terminated, truncated) -> float:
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
        states, actions, rewards, next_states, terminated, truncated = zip(*mini_batch)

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
        terminated = torch.as_tensor( # always False
            terminated,
            dtype=torch.bool,
            device=self.device
        )
        
        # Compute TD targets
        with torch.no_grad():
            next_q_values = self.target_network(next_states)  
            max_next_q_values = next_q_values.max(dim=1).values
            targets = rewards + self.gamma * (~terminated).float() * max_next_q_values

        # Compute current prediction
        q_values = self.q_network(states)
        predictions = torch.gather(q_values, 1, actions.unsqueeze(1)).squeeze(1)
        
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
        }   

    def load_state_dict(self, state_dict: dict):
        self.q_network.load_state_dict(state_dict["q_network"])
        self.target_network.load_state_dict(state_dict["target_network"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        self.learn_step = state_dict["learn_step"]
