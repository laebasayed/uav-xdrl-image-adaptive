"""
PPO (PROXIMAL POLICY OPTIMIZATION) REINFORCEMENT LEARNING AGENT
=============================================================

File: ppo_agent.py
Purpose: Implement PPO algorithm for continuous UAV control
Reference: Thesis Section 6.2 - Proximal Policy Optimization
          Thesis Algorithm 6 - PPO Update Rule
          Thesis Table 4.3 - Hyperparameters

ALGORITHM: Proximal Policy Optimization (PPO)
Motivation: Simple, stable, on-policy learning with clipped objective

Key Features:
    1. Clipped surrogate objective: Prevents large policy updates
    2. On-policy learning: Uses recent experience without replay buffer
    3. Generalized Advantage Estimation (GAE): Reduces variance
    4. Value network: Estimates state value for advantage calculation

Thesis Comparison (Table 4.4):
    - Convergence: 3300 episodes (slower than TD3)
    - Success rate: 77% in 40% fog (same as TD3)
    - Average reward: 181.2 (vs 191.5 for TD3)
    - Selected as secondary algorithm (TD3 converged faster)

Reference: Schulman et al., "Proximal Policy Optimization Algorithms" 
           (arXiv:1707.06347)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional
from collections import deque


# ============================================================================
# ACTOR-CRITIC NETWORK
# ============================================================================

class ActorCritic(nn.Module):
    """
    Actor-Critic Network: Shared feature extraction + dual heads.
    
    Architecture:
        Input: [B, state_dim]
        └─ Shared FC(256) + ReLU
           └─ Shared FC(256) + ReLU
              ├─ Actor head: FC(action_dim) + Tanh
              │  └─ Output μ: mean of action distribution
              │
              ├─ log(σ): Learnable parameter for action std
              │  └─ Output [B, action_dim]
              │
              └─ Critic head: FC(1)
                 └─ Output V(s): state value estimate
    
    PPO uses Gaussian policy: π(a|s) ~ N(μ(s), σ²(s))
    
    Reference: Thesis Algorithm 6 - Actor-Critic Architecture
    """
    
    def __init__(self, state_dim: int, action_dim: int, max_action: float = 1.0):
        super(ActorCritic, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        
        # Shared feature extraction
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        
        # Actor head (policy)
        self.actor_mean = nn.Linear(256, action_dim)
        self.actor_logstd = nn.Parameter(
            torch.zeros(action_dim)  # Learnable log(std)
        )
        
        # Critic head (value function)
        self.critic = nn.Linear(256, 1)
        
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass computing both policy and value.
        
        Args:
            state: [B, state_dim]
        
        Returns:
            logits: [B, action_dim] for policy
            value: [B, 1] state value estimate
        """
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        
        # Actor output (mean of Gaussian)
        mean = self.max_action * self.tanh(self.actor_mean(x))
        
        # Standard deviation (exp of learnable log-std)
        std = torch.exp(self.actor_logstd)
        
        # Value estimate
        value = self.critic(x)
        
        return mean, std, value
    
    def get_action_dist(self, state: torch.Tensor) -> Tuple[torch.distributions.Distribution, torch.Tensor]:
        """
        Get action distribution for sampling.
        
        Returns:
            dist: torch.distributions.Normal
            value: State value estimate
        """
        mean, std, value = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        return dist, value


# ============================================================================
# ROLLOUT BUFFER
# ============================================================================

class RolloutBuffer:
    """
    Buffer for storing trajectories in PPO.
    
    Unlike replay buffer (off-policy), PPO uses on-policy learning:
    Collect trajectories, compute advantages, then clear buffer.
    
    Reference: Thesis Algorithm 6 - Trajectory Collection
    """
    
    def __init__(self, state_dim: int, action_dim: int, buffer_size: int = 2048):
        """
        Initialize rollout buffer.
        
        Args:
            state_dim: Dimension of state
            action_dim: Dimension of action
            buffer_size: Max trajectory length (Thesis: 2048)
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.buffer_size = buffer_size
        
        # Storage
        self.states = np.zeros((buffer_size, state_dim))
        self.actions = np.zeros((buffer_size, action_dim))
        self.rewards = np.zeros(buffer_size)
        self.values = np.zeros(buffer_size)
        self.log_probs = np.zeros(buffer_size)
        self.dones = np.zeros(buffer_size)
        self.advantages = np.zeros(buffer_size)
        self.returns = np.zeros(buffer_size)
        
        self.ptr = 0
    
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool
    ):
        """Store transition."""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        self.ptr += 1
    
    def compute_advantages(self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95):
        """
        Compute advantages using GAE (Generalized Advantage Estimation).
        
        GAE formula:
            Â_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
        
        Where δ_t = r_t + γV(s_{t+1}) - V(s_t) (TD residual)
        
        Reference: Thesis Equation 6.3 - GAE
        """
        advantages = np.zeros(self.ptr)
        gae = 0
        
        next_value = last_value
        for t in reversed(range(self.ptr)):
            if t == self.ptr - 1:
                next_value_t = last_value
            else:
                next_value_t = self.values[t + 1]
            
            # TD residual
            delta = self.rewards[t] + gamma * next_value_t * (1 - self.dones[t]) - self.values[t]
            
            # GAE update
            gae = delta + gamma * gae_lambda * (1 - self.dones[t]) * gae
            advantages[t] = gae
        
        self.advantages[:self.ptr] = advantages
        self.returns[:self.ptr] = advantages + self.values[:self.ptr]
    
    def get(self, batch_size: int):
        """Yield mini-batches for training."""
        indices = np.arange(self.ptr)
        np.random.shuffle(indices)
        
        for start_idx in range(0, self.ptr, batch_size):
            batch_indices = indices[start_idx:min(start_idx + batch_size, self.ptr)]
            
            yield (
                torch.FloatTensor(self.states[batch_indices]),
                torch.FloatTensor(self.actions[batch_indices]),
                torch.FloatTensor(self.log_probs[batch_indices]),
                torch.FloatTensor(self.advantages[batch_indices]),
                torch.FloatTensor(self.returns[batch_indices]),
            )
    
    def clear(self):
        """Clear buffer for new trajectory."""
        self.ptr = 0


# ============================================================================
# PPO AGENT
# ============================================================================

class PPOAgent:
    """
    Proximal Policy Optimization (PPO) Agent for continuous control.
    
    Key Algorithm Components:
    
    1. CLIPPED SURROGATE OBJECTIVE:
       L^CLIP(θ) = max(-r_t(θ) * Â_t, -clip(r_t(θ), 1-ε, 1+ε) * Â_t)
       
       This prevents large policy updates while still adapting to high advantages.
    
    2. ON-POLICY LEARNING:
       Collect trajectories from current policy, compute advantages, then update.
       No replay buffer - more data-efficient but less sample-efficient.
    
    3. GENERALIZED ADVANTAGE ESTIMATION:
       Â_t = Σ(γλ)^l * δ_{t+l}
       
       Balances bias-variance tradeoff via λ parameter.
    
    4. VALUE FUNCTION CONSTRAINT:
       Also optimize value function to minimize MSE on returns.
    
    Training Loop (Thesis Algorithm 6):
        For each episode:
            1. Collect trajectory: a = π(s) (deterministic sampling)
            2. Compute advantages using GAE
            3. For n_epochs:
                - Sample mini-batch from trajectory
                - Compute policy gradient with clipping
                - Compute value loss
                - Update networks
    
    Thesis Comparison to TD3:
        TD3: 2400 episodes to converge, 191.5 avg reward
        PPO: 3300 episodes to converge, 181.2 avg reward
        
        TD3 selected for faster convergence, but PPO proves
        image-adaptive defogging works for both algorithms.
    
    Reference: Schulman et al. arXiv:1707.06347
               Thesis Section 6.2 - PPO Algorithm
               Thesis Table 4.3 - Hyperparameters
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 1.0,
        device: str = 'cpu',
        # Hyperparameters (from Thesis Table 4.3)
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        n_epochs: int = 10,
        batch_size: int = 64,
        rollout_size: int = 2048,
        max_grad_norm: float = 0.5,
    ):
        """
        Initialize PPO agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            max_action: Maximum action value
            device: 'cpu' or 'cuda'
            
            HYPERPARAMETERS (from Thesis Table 4.3):
            learning_rate: 3e-4 (Adam optimizer LR)
            gamma: 0.99 (discount factor)
            gae_lambda: 0.95 (GAE smoothing parameter)
            clip_ratio: 0.2 (PPO clipping range [1-ε, 1+ε])
            n_epochs: 10 (update passes per trajectory)
            batch_size: 64 (mini-batch size)
            rollout_size: 2048 (trajectory collection length)
            max_grad_norm: 0.5 (gradient clipping)
        
        Reference: Thesis Table 4.3 - PPO Hyperparameters
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.device = device
        
        # Hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.rollout_size = rollout_size
        self.max_grad_norm = max_grad_norm
        
        # Network
        self.network = ActorCritic(state_dim, action_dim, max_action).to(device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=learning_rate
        )
        
        # Rollout buffer
        self.rollout_buffer = RolloutBuffer(state_dim, action_dim, rollout_size)
    
    # ================================================================
    # ACTION SELECTION & TRAJECTORY COLLECTION
    # ================================================================
    
    def select_action(self, state: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        Select action from policy and return action log-probability & value.
        
        Args:
            state: Current state [state_dim]
        
        Returns:
            action: [action_dim] sampled action
            log_prob: Log probability of action
            value: State value estimate
        
        Reference: Thesis Algorithm 6 - Action Selection
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            dist, value = self.network.get_action_dist(state_tensor)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum()
        
        action = action.cpu().numpy()[0]
        log_prob = log_prob.cpu().item()
        value = value.cpu().item()
        
        return action, log_prob, value
    
    def remember(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool
    ):
        """Store experience in rollout buffer."""
        self.rollout_buffer.add(state, action, reward, value, log_prob, done)
    
    # ================================================================
    # TRAINING UPDATE
    # ================================================================
    
    def train(self, last_value: float = 0.0) -> Dict[str, float]:
        """
        Perform PPO training on collected trajectory.
        
        Updates policy and value function for n_epochs passes.
        
        Args:
            last_value: Value estimate for terminal state
        
        Returns:
            losses: Dictionary with loss values
        
        Reference: Thesis Algorithm 6 - Training Loop
        """
        # Compute advantages
        self.rollout_buffer.compute_advantages(
            last_value,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda
        )
        
        mean_loss = 0.0
        mean_policy_loss = 0.0
        mean_value_loss = 0.0
        updates = 0
        
        # Multiple passes through data
        for epoch in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                states, actions, old_log_probs, advantages, returns = batch
                states = states.to(self.device)
                actions = actions.to(self.device)
                old_log_probs = old_log_probs.to(self.device)
                advantages = advantages.to(self.device)
                returns = returns.to(self.device)
                
                # Get current policy evaluation
                dist, values = self.network.get_action_dist(states)
                new_log_probs = dist.log_prob(actions).sum(dim=1)
                
                # ================================================================
                # POLICY LOSS: Clipped PPO objective
                # ================================================================
                
                # Probability ratio
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # Clipped surrogate objective
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # ================================================================
                # VALUE LOSS: MSE on value targets
                # ================================================================
                
                value_loss = F.mse_loss(values.squeeze(), returns)
                
                # ================================================================
                # COMBINED LOSS & BACKPROP
                # ================================================================
                
                total_loss = policy_loss + 0.5 * value_loss
                
                self.optimizer.zero_grad()
                total_loss.backward()
                
                # Gradient clipping
                nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.max_grad_norm
                )
                
                self.optimizer.step()
                
                mean_loss += total_loss.item()
                mean_policy_loss += policy_loss.item()
                mean_value_loss += value_loss.item()
                updates += 1
        
        # Clear buffer for new trajectory
        average_loss = mean_loss / updates if updates > 0 else 0.0
        self.rollout_buffer.clear()
        
        return {
            'total_loss': average_loss,
            'policy_loss': mean_policy_loss / updates if updates > 0 else 0.0,
            'value_loss': mean_value_loss / updates if updates > 0 else 0.0,
        }
    
    # ================================================================
    # SAVE / LOAD
    # ================================================================
    
    def save(self, filepath: str):
        """Save agent network to checkpoint."""
        torch.save(self.network.state_dict(), filepath)
    
    def load(self, filepath: str):
        """Load agent network from checkpoint."""
        self.network.load_state_dict(torch.load(filepath, map_location=self.device))
    
    # ================================================================
    # STATISTICS
    # ================================================================
    
    def get_buffer_usage(self) -> float:
        """Get current rollout buffer usage percentage."""
        return self.rollout_buffer.ptr / self.rollout_size


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("PPO AGENT TEST")
    print("="*70)
    
    # Create agent
    agent = PPOAgent(
        state_dim=6,
        action_dim=3,
        max_action=1.0,
        device='cpu'
    )
    
    print(f"\nAgent initialized:")
    print(f"  State dimension: {agent.state_dim}")
    print(f"  Action dimension: {agent.action_dim}")
    print(f"  Learning rate: 3e-4")
    print(f"  Discount factor (gamma): {agent.gamma}")
    print(f"  GAE lambda: {agent.gae_lambda}")
    print(f"  Clipping range: ±{agent.clip_ratio}")
    print(f"  Update epochs: {agent.n_epochs}")
    
    # Test action selection
    print(f"\n1. Action Selection:")
    dummy_state = np.random.randn(6)
    action, log_prob, value = agent.select_action(dummy_state)
    print(f"   Input state: {dummy_state}")
    print(f"   Output action: {action}")
    print(f"   Log probability: {log_prob:.4f}")
    print(f"   Value estimate: {value:.4f}")
    
    # Collect trajectory
    print(f"\n2. Collecting Trajectory:")
    for step in range(100):
        s = np.random.randn(6)
        a, lp, v = agent.select_action(s)
        r = np.random.randn()
        d = step == 99
        agent.remember(s, a, r, v, lp, d)
    
    print(f"   Buffer usage: {agent.get_buffer_usage()*100:.1f}%")
    
    # Train
    print(f"\n3. Training on Trajectory:")
    losses = agent.train(last_value=0.0)
    print(f"   Total loss: {losses['total_loss']:.4f}")
    print(f"   Policy loss: {losses['policy_loss']:.4f}")
    print(f"   Value loss: {losses['value_loss']:.4f}")
    print(f"   Buffer after train: {agent.get_buffer_usage()*100:.1f}%")
    
    print(f"\n{'='*70}\n")
