"""
=====================================================
 Multi-Agent Deep Q-Network (MARL Agent)
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Implements Multi-Agent Deep Reinforcement Learning
 where each agent manages one cloud region's scaling.
 Features:
   - One Q-network per region agent
   - Shared experience replay buffer
   - Epsilon-greedy exploration with decay
   - Emergency scale-up action gated by anomaly flag
=====================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MARL_CONFIG


# ====================================================
# Q-Network Architecture
# ====================================================
class QNetwork(nn.Module):
    """
    Deep Q-Network that maps states to Q-values for
    each possible action. Uses a standard MLP with
    ReLU activations and layer normalization.

    State: [traffic, current_servers, anomaly_flag, confidence]
    Actions: [decrease, stay, increase, emergency_scale_up]
    """

    def __init__(self, state_dim=None, action_dim=None, hidden_dim=None):
        super().__init__()
        state_dim = state_dim or MARL_CONFIG["state_dim"]
        action_dim = action_dim or MARL_CONFIG["action_dim"]
        hidden_dim = hidden_dim or MARL_CONFIG["hidden_dim"]

        # Deep Q-Network layers
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )

    def forward(self, state):
        """
        Forward pass: map state to Q-values.

        Args:
            state: Tensor of shape (batch, state_dim)

        Returns:
            Q-values tensor of shape (batch, action_dim)
        """
        return self.network(state)


# ====================================================
# Shared Experience Replay Buffer
# ====================================================
class SharedReplayBuffer:
    """
    Shared experience replay buffer used by all agents.
    Stores transitions (state, action, reward, next_state, done)
    from all regions and allows uniform random sampling.

    Sharing experiences across agents enables cooperative
    learning — agents can learn from each other's experiences.
    """

    def __init__(self, capacity=None):
        capacity = capacity or MARL_CONFIG["replay_buffer_size"]
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, region_id=0):
        """
        Store a transition in the replay buffer.

        Args:
            state: Current state (numpy array)
            action: Action taken (int)
            reward: Reward received (float)
            next_state: Resulting state (numpy array)
            done: Episode termination flag (bool)
            region_id: ID of the region agent (int)
        """
        self.buffer.append((state, action, reward, next_state, done, region_id))

    def sample(self, batch_size=None):
        """
        Sample a random mini-batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Tuple of batched (states, actions, rewards, next_states, dones)
        """
        batch_size = batch_size or MARL_CONFIG["batch_size"]
        batch_size = min(batch_size, len(self.buffer))

        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, _ = zip(*batch)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ====================================================
# Single Region RL Agent
# ====================================================
class RegionAgent:
    """
    A single DQN agent that manages scaling for one
    cloud region. Each agent has its own Q-network
    and target network but shares the replay buffer.

    Actions:
      0 = Decrease servers
      1 = Keep servers same
      2 = Increase servers
      3 = Emergency scale-up (only when anomaly flagged)
    """

    ACTION_NAMES = ["Decrease", "Stay", "Increase", "Emergency Scale-Up"]

    def __init__(self, region_name, device=None):
        """
        Initialize a region agent.

        Args:
            region_name: Name of the cloud region (e.g., 'US')
            device: PyTorch device (CPU/GPU)
        """
        self.region_name = region_name
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Q-Network (online) and Target Network (frozen copy)
        self.q_network = QNetwork().to(self.device)
        self.target_network = QNetwork().to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        # Optimizer for the Q-network
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=MARL_CONFIG["learning_rate"]
        )

        # Exploration parameters
        self.epsilon = MARL_CONFIG["epsilon_start"]
        self.epsilon_min = MARL_CONFIG["epsilon_end"]
        self.epsilon_decay = MARL_CONFIG["epsilon_decay"]

        # Training parameters
        self.gamma = MARL_CONFIG["gamma"]
        self.batch_size = MARL_CONFIG["batch_size"]

    def select_action(self, state, anomaly_flag=False, eval_mode=False):
        """
        Select an action using epsilon-greedy policy.

        The emergency scale-up action (3) is only available
        when an anomaly is detected, ensuring it is used
        only during genuine traffic spikes.

        Args:
            state: Current environment state (numpy array)
            anomaly_flag: Whether anomaly is detected (bool)

        Returns:
            Selected action index (int)
        """
        # Epsilon-greedy exploration
        eps = 0.0 if eval_mode else self.epsilon
        if random.random() < eps:
            # Random action (explore)
            if anomaly_flag:
                action = random.randint(0, 3)  # All actions available
            else:
                action = random.randint(0, 2)  # Exclude emergency action
        else:
            # Greedy action (exploit)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)

            # Gate emergency action: set Q-value to -inf if no anomaly
            if not anomaly_flag:
                q_values[0, 3] = float('-inf')

            action = q_values.argmax(dim=1).item()

        return action

    def learn(self, replay_buffer):
        """
        Update Q-network using a mini-batch from the replay buffer.

        Uses Double DQN update rule:
          Q_target = reward + gamma * Q_target_net(next_state, argmax_a Q_online(next_state, a))

        Args:
            replay_buffer: SharedReplayBuffer instance

        Returns:
            Training loss (float), or None if buffer too small
        """
        if len(replay_buffer) < self.batch_size:
            return None

        # Sample mini-batch
        states, actions, rewards, next_states, dones = replay_buffer.sample(self.batch_size)

        # Convert to tensors
        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q-values for the actions taken
        current_q = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze()

        # Target Q-values using target network (Double DQN)
        with torch.no_grad():
            # Select best action using online network
            best_actions = self.q_network(next_states_t).argmax(dim=1)
            # Evaluate using target network
            next_q = self.target_network(next_states_t).gather(
                1, best_actions.unsqueeze(1)
            ).squeeze()
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        # Calculate loss and update
        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def update_target_network(self):
        """
        Copy online Q-network weights to target network.
        Called periodically to stabilize training.
        """
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        """
        Decay exploration rate after each episode.
        Gradually shifts from exploration to exploitation.
        """
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def save(self, filepath):
        """Save agent's Q-network weights."""
        torch.save(self.q_network.state_dict(), filepath)

    def load(self, filepath):
        """Load pre-trained Q-network weights."""
        self.q_network.load_state_dict(
            torch.load(filepath, map_location=self.device)
        )
        self.target_network.load_state_dict(self.q_network.state_dict())


# ====================================================
# Multi-Agent System Coordinator
# ====================================================
class MARLSystem:
    """
    Coordinates multiple region agents and their shared
    replay buffer for cooperative training.
    """

    def __init__(self, region_names):
        """
        Initialize the MARL system with one agent per region.

        Args:
            region_names: List of region names
        """
        self.region_names = region_names

        # Create one RL agent per cloud region
        self.agents = {
            name: RegionAgent(name) for name in region_names
        }

        # Shared experience replay buffer across all agents
        self.replay_buffer = SharedReplayBuffer()

        print(f"[MARL] Initialized {len(self.agents)} agents: {region_names}")
        print(f"[MARL] Shared replay buffer capacity: "
              f"{MARL_CONFIG['replay_buffer_size']}")

    def select_actions(self, states, anomaly_flags, eval_mode=False):
        """
        Each agent selects an action for its region.

        Args:
            states: dict mapping region_name to state array
            anomaly_flags: dict mapping region_name to bool

        Returns:
            dict mapping region_name to action index
        """
        actions = {}
        for name in self.region_names:
            actions[name] = self.agents[name].select_action(
                states[name], anomaly_flags.get(name, False), eval_mode=eval_mode
            )
        return actions

    def store_experiences(self, transitions):
        """
        Store transitions from all agents into the shared buffer.

        Args:
            transitions: dict mapping region_name to
                         (state, action, reward, next_state, done)
        """
        for i, name in enumerate(self.region_names):
            s, a, r, ns, d = transitions[name]
            self.replay_buffer.push(s, a, r, ns, d, region_id=i)

    def train_agents(self):
        """
        Train all agents from the shared replay buffer.

        Returns:
            dict mapping region_name to training loss
        """
        losses = {}
        for name in self.region_names:
            loss = self.agents[name].learn(self.replay_buffer)
            losses[name] = loss
        return losses

    def decay_all_epsilons(self):
        """Decay exploration rate for all agents."""
        for agent in self.agents.values():
            agent.decay_epsilon()

    def update_all_targets(self):
        """Update target networks for all agents."""
        for agent in self.agents.values():
            agent.update_target_network()

    def save_all(self, directory):
        """Save all agent models to a directory."""
        os.makedirs(directory, exist_ok=True)
        for name, agent in self.agents.items():
            filepath = os.path.join(directory, f"agent_{name}.pth")
            agent.save(filepath)
        print(f"[MARL] All agent models saved to: {directory}")

    def load_all(self, directory):
        """Load all agent models from a directory."""
        for name, agent in self.agents.items():
            filepath = os.path.join(directory, f"agent_{name}.pth")
            if os.path.exists(filepath):
                agent.load(filepath)
        print(f"[MARL] All agent models loaded from: {directory}")
