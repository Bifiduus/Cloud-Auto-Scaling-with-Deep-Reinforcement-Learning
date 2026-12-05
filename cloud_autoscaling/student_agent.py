"""Student work: implement DQN + replay + target network here.

Do not import or use the simulator's internal hidden variables during action
selection. `observation` is the agent's input; `info` is for diagnostics only.
"""

import torch
import torch.nn as nn
import torch.optim as optim

from replay_buffers import ReplayBuffer


class DQN(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int):
        super(DQN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.network(x)

class DQNAgent:
    def __init__(
            self, 
            observation_dim: int, 
            action_dim: int, 
            alpha: float,
            gamma: float,
            target_update_freq: int,
            agent_rng: np.random.Generator,
            replay_rng: np.random.Generator,
            batch_size: int,
            replay_capacity: int
    ):
        # TODO: Q network, target network, optimizer, replay buffer.
        self.gamma = gamma
        self.actions: Sequence[int] = range(action_dim)

        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.learn_step = 0

        self.q_network = DQN(observation_dim, action_dim)
        self.target_network = DQN(observation_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.RMSprop(self.q_network.parameters(), lr=alpha)
        self.loss_fn = nn.MSELoss()

        self.replay_buffer = ReplayBuffer(capacity=replay_capacity, rng=replay_rng)

        self.rng = agent_rng

    def act(self, observation, epsilon: float = 0.0) -> int:
        # TODO: epsilon-greedy action selection.
        if self.rng.random() < epsilon:  # random exploration
            action = self.rng.choice(self.actions)
        else:  # follow policy
            with torch.no_grad():
                state_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                q_values = self.q_network(state_tensor).squeeze(0)
                
                best_q_value = torch.max(q_values)
                best_actions = torch.nonzero(q_values == best_q_value, as_tuple=True)[0]
                action = self.rng.choice(best_actions.numpy())

        return int(action)


    def update(self, state, action, reward, next_state, terminated, truncated):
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

        mini_batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, terminated, truncated = zip(*mini_batch)

        states = torch.as_tensor(states, dtype=torch.float32)
        actions = torch.as_tensor(actions, dtype=torch.int64)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        next_states = torch.as_tensor(next_states, dtype=torch.float32)
        terminated = torch.as_tensor(terminated, dtype=torch.bool)
        # truncated = torch.as_tensor(truncated, dtype=torch.bool)
        
        with torch.no_grad():
            next_q_values = self.target_network(next_states)  
            max_next_q_values = torch.max(next_q_values, dim=1).values
            targets = rewards + self.gamma * (~terminated).float() * max_next_q_values

        q_values = self.q_network(states)
        predictions = torch.gather(q_values, dim=1, actions.unsqueeze(1)).squeeze(1)
        
        loss = self.loss_fn(predictions, targets)
            
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_step += 1

        if self.learn_step % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        
        
