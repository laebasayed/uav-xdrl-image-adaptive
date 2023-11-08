"""
TD3 (TWIN DELAYED DDPG) REINFORCEMENT LEARNING AGENT
====================================================

File: td3_agent.py
Purpose: Implement TD3 algorithm for continuous UAV control
Reference: Thesis Section 6.1 - Twin Delayed DDPG Policy Optimization
          Thesis Algorithm 5 - TD3 Update Rule
          Thesis Table 4.3 - Hyperparameters

ALGORITHM: Twin Delayed DDPG (TD3)
Motivation: Reduce overestimation bias in Q-function learning

Key Features:
    1. Twin Q-networks: Compute Q-values from two networks, use minimum
    2. Delayed policy updates: Update policy less frequently than Q-networks
    3. Target policy smoothing: Add noise to targets for robustness
    4. Separate replay buffer for experience storage

Thesis Results (Table 4.4):
    - Convergence: 2400 episodes (37% faster than PPO)
    - Success rate: 77% in 40% fog
    - Average reward: 191.5
    - Selected as primary algorithm due to sample efficiency

Reference: Fujimoto et al., "Addressing Function Approximation Error 
           in Actor-Critic Methods" (ICML 2018)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional
from collections import deque
import random


# ============================================================================
# REPLAY BUFFER
# ============================================================================

class ReplayBuffer:
    """
    Experience replay buffer for TD3 training.
    
    Stores (state, action, reward, next_state, done) tuples.
    Sampling provides mini-batches for network updates.
    
    Reference: Thesis Section 6.1 - Replay Buffer Design
    """
    
    def __init__(self, capacity: int = 50000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
                     (Thesis Table 4.3: 50,000)
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store experience in buffer."""
        self.buffer.append((
            np.copy(state),
            np.copy(action),
            reward,
            np.copy(next_state),
            done
        ))
    
    def sample(self, batch_size: int = 128) -> Tuple[np.ndarray, ...]:
        """
        Sample mini-batch from buffer.
        
        Args:
            batch_size: Number of transitions to sample
                       (Thesis Table 4.3: 128)
        
        Returns:
            states, actions, rewards, next_states, dones: Stacked arrays
        """
        transitions = random.sample(self.buffer, batch_size)
        
        states = np.array([t[0] for t in transitions])
        actions = np.array([t[1] for t in transitions])
        rewards = np.array([t[2] for t in transitions])
        next_states = np.array([t[3] for t in transitions])
        dones = np.array([t[4] for t in transitions])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int = 128) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= batch_size


# ============================================================================
# ACTOR (POLICY) NETWORK
# ============================================================================

class Actor(nn.Module):
    """
    Actor Network: Maps state → action.
    
    Architecture:
        Input: [B, state_dim]
        └─ FC(256) + ReLU
           └─ FC(256) + ReLU
              └─ FC(action_dim) + Tanh
                 └─ Output: [B, action_dim] ∈ [-1, 1]
    
    The output is scaled by action scaling factors before execution.
    
    Reference: Thesis Algorithm 5 - Actor Network
    """
    
    def __init__(self, state_dim: int, action_dim: int, max_action: float = 1.0):
        super(Actor, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        
        # Network layers
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, action_dim)
        
        # Activation functions
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Compute action from state.
        
        Args:
            state: [B, state_dim] state tensor
        
        Returns:
            action: [B, action_dim] action in [-1, 1]
        """
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        action = self.tanh(self.fc3(x))
        
        return action * self.max_action


# ============================================================================
# CRITIC (Q-VALUE) NETWORKS
# ============================================================================

class Critic(nn.Module):
    """
    Critic Network: Maps (state, action) → Q-value.
    
    TD3 uses TWO critic networks to address overestimation bias.
    Architecture identical for both:
    
        Input: [B, state_dim + action_dim]
        └─ FC(256) + ReLU
           └─ FC(256) + ReLU
              └─ FC(1)
                 └─ Output: [B, 1] (scalar Q-value)
    
    Key insight: Takes concatenated state-action pair as input.
    
    Reference: Thesis Algorithm 5 - Critic Networks
    """
    
    def __init__(self, state_dim: int, action_dim: int):
        super(Critic, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Network layers (Q1)
        self.fc1_q1 = nn.Linear(state_dim + action_dim, 256)
        self.fc2_q1 = nn.Linear(256, 256)
        self.fc3_q1 = nn.Linear(256, 1)
        
        # Network layers (Q2) - for twin architecture
        self.fc1_q2 = nn.Linear(state_dim + action_dim, 256)
        self.fc2_q2 = nn.Linear(256, 256)
        self.fc3_q2 = nn.Linear(256, 1)
        
        self.relu = nn.ReLU()
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Q-values from both networks.
        
        Args:
            state: [B, state_dim]
            action: [B, action_dim]
        
        Returns:
            q1, q2: [B, 1] Q-values from first and second networks
        
        Reference: Thesis Equation 6.1 - Dual Q-learning
        """
        # Concatenate state and action
        sa = torch.cat([state, action], dim=1)
        
        # Q1 network
        x1 = self.relu(self.fc1_q1(sa))
        x1 = self.relu(self.fc2_q1(x1))
        q1 = self.fc3_q1(x1)
        
        # Q2 network (shares input, separate parameters)
        x2 = self.relu(self.fc1_q2(sa))
        x2 = self.relu(self.fc2_q2(x2))
        q2 = self.fc3_q2(x2)
        
        return q1, q2
    
    def Q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Compute Q1 only (faster during policy selection)."""
        sa = torch.cat([state, action], dim=1)
        x1 = self.relu(self.fc1_q1(sa))
        x1 = self.relu(self.fc2_q1(x1))
        q1 = self.fc3_q1(x1)
        return q1


# ============================================================================
# TD3 AGENT
# ============================================================================

class TD3Agent:
    """
    Twin Delayed DDPG (TD3) Agent for continuous control.
    
    Key Algorithm Components:
    
    1. TWIN Q-NETWORKS:
       Use two Q-networks and take minimum: Q = min(Q1, Q2)
       This addresses overestimation in Q-learning.
    
    2. DELAYED POLICY UPDATES:
       Update actor only every d steps (Thesis: d=2)
       This reduces error accumulation in policy gradient.
    
    3. TARGET POLICY SMOOTHING:
       Add Gaussian noise to target action: ã = π(s') + ε
       Improves robustness to outliers.
    
    4. EXPERIENCE REPLAY:
       Store transitions in buffer, sample mini-batches.
       Breaks temporal correlations in data.
    
    Training Loop (Thesis Algorithm 5):
        For each episode:
            For each step:
                1. Select action: a = π(s) + noise
                2. Execute, get (s, a, r, s', done)
                3. Store in replay buffer
                4. Sample mini-batch from buffer
                5. Update critics: MSE loss on TD target
                6. Update actor (every d steps): Policy gradient
                7. Update targets: Soft update with τ
    
    Reference: Fujimoto et al. ICML 2018
               Thesis Section 6.1 - TD3 Algorithm
               Thesis Table 4.3 - Hyperparameters
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 1.0,
        device: str = 'cpu',
        # Hyperparameters (from Thesis Table 4.3)
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_delay: int = 2,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        batch_size: int = 128,
        buffer_capacity: int = 50000,
    ):
        """
        Initialize TD3 agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            max_action: Maximum action value (for scaling)
            device: 'cpu' or 'cuda'
            
            HYPERPARAMETERS (from Thesis Table 4.3):
            learning_rate: 1e-3 (Adam optimizer LR)
            gamma: 0.99 (discount factor)
            tau: 0.005 (target network soft-update rate)
            policy_delay: 2 (update actor every N critic updates)
            policy_noise: 0.2 (Gaussian noise std for target policy smoothing)
            noise_clip: 0.5 (clip noise to [-noise_clip, noise_clip])
            batch_size: 128 (mini-batch size)
            buffer_capacity: 50,000 (replay buffer size)
        
        Reference: Thesis Table 4.3 - TD3 Hyperparameters
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.device = device
        
        # Hyperparameters
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.batch_size = batch_size
        
        # Networks
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=learning_rate
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        # Training counter (for delayed updates)
        self.total_it = 0
    
    # ================================================================
    # ACTION SELECTION
    # ================================================================
    
    def select_action(
        self,
        state: np.ndarray,
        training: bool = True,
        exploration_noise: float = 0.1
    ) -> np.ndarray:
        """
        Select action from policy with optional exploration noise.
        
        Args:
            state: Current state [state_dim]
            training: If True, add exploration noise
            exploration_noise: Standard deviation of exploration noise
        
        Returns:
            action: [action_dim] action to execute
        
        Reference: Thesis Algorithm 5 - Action Selection
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        
        # Add exploration noise during training
        if training:
            noise = np.random.normal(0, exploration_noise, size=self.action_dim)
            action = np.clip(action + noise, -self.max_action, self.max_action)
        
        return action
    
    # ================================================================
    # TRAINING UPDATE
    # ================================================================
    
    def train(self) -> Dict[str, float]:
        """
        Perform one training update from replay buffer mini-batch.
        
        Update process:
            1. Sample mini-batch from replay buffer
            2. Compute TD target using target networks
            3. Update critic networks (Q1 and Q2)
            4. Update actor network (every policy_delay steps)
            5. Soft-update target networks
        
        Returns:
            losses: Dictionary with critic_loss, actor_loss (if updated)
        
        Reference: Thesis Algorithm 5 - Training Loop
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return {}
        
        losses = {}
        
        # Sample mini-batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # ================================================================
        # CRITIC UPDATE: Minimize TD error
        # ================================================================
        
        with torch.no_grad():
            # Target policy smoothing: add noise to target actions
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (self.actor_target(next_states) + noise).clamp(
                -self.max_action, self.max_action
            )
            
            # Double Q-learning: use minimum Q-value from two networks
            q1_target, q2_target = self.critic_target(next_states, next_actions)
            q_target = torch.min(q1_target, q2_target)
            
            # Bellman target: y = r + γ * (1 - done) * min(Q1, Q2)
            td_target = rewards + (1 - dones) * self.gamma * q_target
        
        # Compute Q-loss (MSE)
        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)
        
        # Update critic networks
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        losses['critic_loss'] = critic_loss.item()
        
        # ================================================================
        # DELAYED ACTOR & TARGET UPDATE
        # ================================================================
        
        self.total_it += 1
        
        if self.total_it % self.policy_delay == 0:
            # Actor update: maximize Q1 (policy gradient)
            actor_loss = -self.critic.Q1(states, self.actor(states)).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            losses['actor_loss'] = actor_loss.item()
            
            # Soft-update target networks
            self._soft_update_targets()
        
        return losses
    
    def _soft_update_targets(self):
        """
        Soft update target networks: τ * current + (1-τ) * target
        
        Reference: Thesis Equation 6.2 - Target Update Rule
        """
        for target_param, param in zip(
            self.actor_target.parameters(),
            self.actor.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        
        for target_param, param in zip(
            self.critic_target.parameters(),
            self.critic.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    # ================================================================
    # EXPERIENCE STORAGE
    # ================================================================
    
    def remember(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store experience in replay buffer."""
        self.replay_buffer.add(state, action, reward, next_state, done)
    
    # ================================================================
    # SAVE / LOAD
    # ================================================================
    
    def save(self, filepath: str):
        """Save agent networks to checkpoint."""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
        }, filepath)
    
    def load(self, filepath: str):
        """Load agent networks from checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
    
    # ================================================================
    # STATISTICS
    # ================================================================
    
    def get_buffer_size(self) -> int:
        """Get current replay buffer size."""
        return len(self.replay_buffer)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("TD3 AGENT TEST")
    print("="*70)
    
    # Create agent
    agent = TD3Agent(
        state_dim=6,
        action_dim=3,
        max_action=1.0,
        device='cpu'
    )
    
    print(f"\nAgent initialized:")
    print(f"  State dimension: {agent.state_dim}")
    print(f"  Action dimension: {agent.action_dim}")
    print(f"  Learning rate: {agent.learning_rate}")
    print(f"  Discount factor (gamma): {agent.gamma}")
    print(f"  Batch size: {agent.batch_size}")
    print(f"  Buffer capacity: {agent.replay_buffer.capacity}")
    
    # Test action selection
    print(f"\n1. Action Selection:")
    dummy_state = np.random.randn(6)
    action = agent.select_action(dummy_state, training=True)
    print(f"   Input state: {dummy_state}")
    print(f"   Output action: {action}")
    print(f"   Action shape: {action.shape}")
    
    # Fill replay buffer with random data
    print(f"\n2. Filling Replay Buffer:")
    for i in range(200):
        s = np.random.randn(6)
        a = np.random.uniform(-1, 1, 3)
        r = np.random.randn()
        s_next = np.random.randn(6)
        d = np.random.rand() < 0.1
        agent.remember(s, a, r, s_next, d)
    
    print(f"   Buffer size: {agent.get_buffer_size()} / {agent.replay_buffer.capacity}")
    
    # Test training
    print(f"\n3. Training Step:")
    losses = agent.train()
    print(f"   Critic loss: {losses.get('critic_loss', 'N/A'):.4f}")
    if 'actor_loss' in losses:
        print(f"   Actor loss: {losses.get('actor_loss'):.4f}")
    
    print(f"\n{'='*70}\n")
