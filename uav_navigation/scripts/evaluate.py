#!/usr/bin/env python3
"""
COMPREHENSIVE EVALUATION SCRIPT
================================

Evaluates trained agent on custom UE4 landscape.
Computes: crash rate, mean reward, success rate, convergence time.

Usage:
    python evaluate.py --model ./logs/[timestamp]_TD3.pt --episodes 100 --fog 0.4
    python evaluate.py --model ./logs/model.pt --algorithm td3 --comprehensive
"""

import os
import sys
import argparse
import numpy as np
import pickle
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from scipy import stats

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from uav_navigation.thesis_constants import *
from uav_navigation.environment.airsim_env import AirSimLandscapeEnv
from uav_navigation.algorithms.td3_agent import TD3Agent
from uav_navigation.algorithms.ppo_agent import PPOAgent


class EvaluationMetrics:
    """Comprehensive evaluation metrics computation."""
    
    def __init__(self, algorithm, fog_level):
        self.algorithm = algorithm
        self.fog_level = fog_level
        
        # Episode metrics
        self.episode_rewards = []
        self.episode_steps = []
        self.episode_successes = []
        self.episode_crashes = []
        self.episode_distances = []
        self.convergence_times = []
        
        # For state/action dataset
        self.states_dataset = []
        self.actions_dataset = []
        
    def add_episode(self, reward, steps, success, crash, min_distance, path):
        """Add episode metrics."""
        self.episode_rewards.append(reward)
        self.episode_steps.append(steps)
        self.episode_successes.append(int(success))
        self.episode_crashes.append(int(crash))
        self.episode_distances.append(min_distance)
        self.convergence_times.append(steps if success else float('inf'))
    
    def add_trajectory(self, states, actions):
        """Add trajectory data for explainability."""
        self.states_dataset.extend(states)
        self.actions_dataset.extend(actions)
    
    def compute_metrics(self):
        """
        Compute evaluation metrics.
        
        METRICS CALCULATION:
        - success_rate = (# episodes where goal reached) / total_episodes × 100
        - crash_rate = (# episodes with collision) / total_episodes × 100
        - mean_reward = sum(episode_rewards) / total_episodes
        - convergence_time = mean(steps taken in successful episodes)
        """
        n_episodes = len(self.episode_rewards)
        
        metrics = {
            'n_episodes': n_episodes,
            'fog_level': self.fog_level,
            'algorithm': self.algorithm,
            
            # Basic statistics
            'mean_reward': float(np.mean(self.episode_rewards)),
            'std_reward': float(np.std(self.episode_rewards)),
            'min_reward': float(np.min(self.episode_rewards)),
            'max_reward': float(np.max(self.episode_rewards)),
            
            # Convergence/Success metrics
            'success_rate': float(np.mean(self.episode_successes) * 100),
            'crash_rate': float(np.mean(self.episode_crashes) * 100),
            'mean_convergence_time': float(np.mean(self.convergence_times[
                np.isfinite(self.convergence_times)
            ])) if np.any(np.isfinite(self.convergence_times)) else float('inf'),
            'mean_min_distance': float(np.mean(self.episode_distances)),
            
            # Episode length
            'mean_episode_length': float(np.mean(self.episode_steps)),
            'std_episode_length': float(np.std(self.episode_steps)),
            
            # Percentiles
            'reward_25th': float(np.percentile(self.episode_rewards, 25)),
            'reward_50th': float(np.percentile(self.episode_rewards, 50)),
            'reward_75th': float(np.percentile(self.episode_rewards, 75)),
            'success_rate_75th_episodes': float(
                np.mean(self.episode_successes[-n_episodes//4:]) * 100
            ),
            'success_rate_last_25': float(
                np.mean(self.episode_successes[-25:]) * 100 
                if n_episodes >= 25 else 
                np.mean(self.episode_successes) * 100
            )
        }
        
        return metrics
    
    def save_datasets(self, output_dir):
        """Save state/action datasets for LIME/SHAP."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        states_path = output_path / "states_eval.npy"
        actions_path = output_path / "actions_eval.npy"
        
        np.save(states_path, np.array(self.states_dataset))
        np.save(actions_path, np.array(self.actions_dataset))
        
        print(f"✓ Saved {len(self.states_dataset)} states to {states_path}")
        print(f"✓ Saved {len(self.actions_dataset)} actions to {actions_path}")
    
    def plot_results(self, output_dir):
        """Generate evaluation plots."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Rewards distribution
        ax = axes[0, 0]
        ax.hist(self.episode_rewards, bins=20, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(self.episode_rewards), color='r', linestyle='--', 
                  label=f'Mean: {np.mean(self.episode_rewards):.2f}')
        ax.set_xlabel('Episode Reward')
        ax.set_ylabel('Frequency')
        ax.set_title('Reward Distribution')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Success rate per episode
        ax = axes[0, 1]
        ax.plot(self.episode_successes, marker='o', linestyle='', markersize=3, alpha=0.6)
        if len(self.episode_successes) > 20:
            success_ma = np.convolve(self.episode_successes, 
                                    np.ones(20)/20, 
                                    mode='valid')
            ax.plot(range(19, len(self.episode_successes)), success_ma, 
                   linewidth=2, color='red', label='20-ep MA')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Success (0/1)')
        ax.set_title('Success Per Episode')
        ax.set_ylim([-0.1, 1.1])
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Crash rate per episode
        ax = axes[0, 2]
        ax.plot(self.episode_crashes, marker='x', linestyle='', markersize=3, 
               alpha=0.6, color='red')
        if len(self.episode_crashes) > 20:
            crash_ma = np.convolve(self.episode_crashes, 
                                  np.ones(20)/20, 
                                  mode='valid')
            ax.plot(range(19, len(self.episode_crashes)), crash_ma, 
                   linewidth=2, color='darkred', label='20-ep MA')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Crash (0/1)')
        ax.set_title('Crash Per Episode')
        ax.set_ylim([-0.1, 1.1])
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Episode lengths
        ax = axes[1, 0]
        ax.hist(self.episode_steps, bins=20, edgecolor='black', alpha=0.7, color='orange')
        ax.axvline(np.mean(self.episode_steps), color='r', linestyle='--',
                  label=f'Mean: {np.mean(self.episode_steps):.1f}')
        ax.set_xlabel('Episode Length (steps)')
        ax.set_ylabel('Frequency')
        ax.set_title('Episode Length Distribution')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Minimum distance to goal
        ax = axes[1, 1]
        ax.hist(self.episode_distances, bins=20, edgecolor='black', alpha=0.7, color='green')
        ax.axvline(np.mean(self.episode_distances), color='r', linestyle='--',
                  label=f'Mean: {np.mean(self.episode_distances):.2f}m')
        ax.axvline(2.0, color='blue', linestyle=':', label='Success threshold (2m)')
        ax.set_xlabel('Minimum Distance to Goal (m)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distance Distribution')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Summary statistics
        ax = axes[1, 2]
        ax.axis('off')
        
        # Compute statistics
        metrics = self.compute_metrics()
        
        summary_text = f"""
EVALUATION SUMMARY
{'='*40}

Episodes: {metrics['n_episodes']}
Fog Level: {metrics['fog_level']}
Algorithm: {metrics['algorithm'].upper()}

PERFORMANCE METRICS:
  Mean Reward: {metrics['mean_reward']:.2f} (±{metrics['std_reward']:.2f})
  Success Rate: {metrics['success_rate']:.1f}%
  Crash Rate: {metrics['crash_rate']:.1f}%
  
CONVERGENCE:
  Mean Conv. Time: {metrics['mean_convergence_time']:.1f} steps
  Mean Distance: {metrics['mean_min_distance']:.2f}m
  
EPISODE LENGTH:
  Mean: {metrics['mean_episode_length']:.1f} steps
  Std: {metrics['std_episode_length']:.1f} steps
  
PERCENTILES:
  25th: {metrics['reward_25th']:.2f}
  50th (Median): {metrics['reward_50th']:.2f}
  75th: {metrics['reward_75th']:.2f}
        """
        
        ax.text(0.1, 0.5, summary_text, fontfamily='monospace', fontsize=10,
               verticalalignment='center')
        
        plt.tight_layout()
        plot_path = output_path / "evaluation_results.png"
        plt.savefig(plot_path, dpi=150)
        print(f"✓ Saved evaluation plot to {plot_path}")
        plt.close()
    
    def generate_report(self, output_dir):
        """Generate detailed evaluation report."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        metrics = self.compute_metrics()
        
        report = f"""
{'='*70}
COMPREHENSIVE EVALUATION REPORT
{'='*70}

EVALUATION PARAMETERS:
  Algorithm: {metrics['algorithm'].upper()}
  Fog Level: {metrics['fog_level']}
  Episodes: {metrics['n_episodes']}
  Timestamp: {datetime.now().isoformat()}

PERFORMANCE METRICS:
{'─'*70}

1. REWARD METRICS:
   Mean Reward: {metrics['mean_reward']:.4f}
   Std Reward: {metrics['std_reward']:.4f}
   Min Reward: {metrics['min_reward']:.4f}
   Max Reward: {metrics['max_reward']:.4f}
   Median Reward: {metrics['reward_50th']:.4f}
   25th Percentile: {metrics['reward_25th']:.4f}
   75th Percentile: {metrics['reward_75th']:.4f}

2. SUCCESS RATE:
   Overall: {metrics['success_rate']:.2f}%
   Last 25 Episodes: {metrics['success_rate_last_25']:.2f}%
   Last 25% Episodes: {metrics['success_rate_75th_episodes']:.2f}%

3. CRASH RATE:
   Overall: {metrics['crash_rate']:.2f}%

4. CONVERGENCE METRICS:
   Mean Convergence Time: {metrics['mean_convergence_time']:.2f} steps
   Mean Minimum Distance: {metrics['mean_min_distance']:.4f}m

5. EPISODE LENGTH:
   Mean: {metrics['mean_episode_length']:.2f} steps
   Std: {metrics['std_episode_length']:.2f} steps

ANALYSIS:
{'─'*70}

Success/Failure Analysis:
  - Successful episodes: {sum(self.episode_successes)}/{metrics['n_episodes']}
  - Crashed episodes: {sum(self.episode_crashes)}/{metrics['n_episodes']}
  - Other failures: {metrics['n_episodes'] - sum(self.episode_successes) - sum(self.episode_crashes)}/{metrics['n_episodes']}

Convergence Analysis:
  - Success episodes converged in avg: {metrics['mean_convergence_time']:.1f} steps
  - Success threshold was: 2.0 meters
  - Agents reached goal within 2.0m: {sum(self.episode_successes)} times

Performance Trend:
  - Early episodes (1-25): {np.mean(self.episode_successes[:25])*100:.1f}% success
  - Middle episodes: {np.mean(self.episode_successes[max(0,len(self.episode_successes)//2-12):max(0,len(self.episode_successes)//2+13)])*100:.1f}% success
  - Late episodes (last 25): {metrics['success_rate_last_25']:.1f}% success

ENVIRONMENT INTERACTION:
{'─'*70}

Total Steps Executed: {int(np.sum(self.episode_steps))}
Average Steps per Episode: {metrics['mean_episode_length']:.1f}
Total Successful Convergences: {sum(self.episode_successes)}
Average Distance to Goal (when not reached): {metrics['mean_min_distance']:.3f}m

RECOMMENDATIONS:
{'─'*70}

Based on the evaluation results:

1. SUCCESS RATE: {metrics['success_rate']:.1f}%
   {'✓ EXCELLENT - Agent performs very well' if metrics['success_rate'] >= 80 else '✓ GOOD - Agent demonstrates solid performance' if metrics['success_rate'] >= 60 else '⚠ FAIR - Agent needs improvement' if metrics['success_rate'] >= 40 else '✗ POOR - Agent struggles with task'}

2. CRASH RATE: {metrics['crash_rate']:.1f}%
   {'✓ EXCELLENT - Few collisions' if metrics['crash_rate'] <= 10 else '✓ GOOD - Acceptable crash rate' if metrics['crash_rate'] <= 20 else '⚠ FAIR - Moderate crash rate' if metrics['crash_rate'] <= 30 else '✗ POOR - Excessive crashes'}

3. CONVERGENCE: {metrics['mean_convergence_time']:.1f} steps
   {'✓ FAST' if metrics['mean_convergence_time'] < 100 else '✓ MODERATE' if metrics['mean_convergence_time'] < 200 else '⚠ SLOW'}

DATASET GENERATION:
{'─'*70}
States collected: {len(self.states_dataset)}
Actions collected: {len(self.actions_dataset)}
Ready for LIME/SHAP analysis: {'YES' if len(self.states_dataset) > 0 else 'NO'}

{'='*70}
Report generated: {datetime.now().isoformat()}
Output directory: {output_dir}
{'='*70}
"""
        
        report_path = output_path / "evaluation_report.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(report)
        print(f"\n✓ Saved report to {report_path}")


def evaluate_td3(agent, env, metrics, n_episodes):
    """Evaluate TD3 agent."""
    print(f"\n{'='*60}")
    print(f"EVALUATING TD3 AGENT - {n_episodes} Episodes")
    print(f"{'='*60}\n")
    
    for episode in range(n_episodes):
        obs = env.reset()
        episode_reward = 0.0
        episode_steps = 0
        min_distance = float('inf')
        episode_states = []
        episode_actions = []
        
        done = False
        while not done and episode_steps < EPISODE_MAX_STEPS:
            # Select action (deterministic)
            action = agent.select_action(obs, training=False)
            
            # Log trajectory
            episode_states.append(obs.copy())
            episode_actions.append(action.copy())
            
            # Step environment
            obs_next, reward, done, info = env.step(action)
            
            # Track metrics
            episode_reward += reward
            episode_steps += 1
            if 'distance_to_goal' in info:
                min_distance = min(min_distance, info['distance_to_goal'])
            
            obs = obs_next
        
        # Episode results
        success = info.get('success', False)
        crash = info.get('crash', False)
        
        metrics.add_episode(episode_reward, episode_steps, success, crash, 
                           min_distance, episode_steps)
        metrics.add_trajectory(episode_states, episode_actions)
        
        # Print progress
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode+1:3d}/{n_episodes} | "
                  f"Reward: {episode_reward:8.2f} | "
                  f"Steps: {episode_steps:3d} | "
                  f"Success: {'✓' if success else '✗'} | "
                  f"Dist: {min_distance:.2f}m")


def evaluate_ppo(agent, env, metrics, n_episodes):
    """Evaluate PPO agent."""
    print(f"\n{'='*60}")
    print(f"EVALUATING PPO AGENT - {n_episodes} Episodes")
    print(f"{'='*60}\n")
    
    for episode in range(n_episodes):
        obs = env.reset()
        episode_reward = 0.0
        episode_steps = 0
        min_distance = float('inf')
        episode_states = []
        episode_actions = []
        
        done = False
        while not done and episode_steps < EPISODE_MAX_STEPS:
            # Select action (deterministic)
            action = agent.select_action(obs, training=False)
            
            # Log trajectory
            episode_states.append(obs.copy())
            episode_actions.append(action.copy())
            
            # Step environment
            obs_next, reward, done, info = env.step(action)
            
            # Track metrics
            episode_reward += reward
            episode_steps += 1
            if 'distance_to_goal' in info:
                min_distance = min(min_distance, info['distance_to_goal'])
            
            obs = obs_next
        
        # Episode results
        success = info.get('success', False)
        crash = info.get('crash', False)
        
        metrics.add_episode(episode_reward, episode_steps, success, crash, 
                           min_distance, episode_steps)
        metrics.add_trajectory(episode_states, episode_actions)
        
        # Print progress
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode+1:3d}/{n_episodes} | "
                  f"Reward: {episode_reward:8.2f} | "
                  f"Steps: {episode_steps:3d} | "
                  f"Success: {'✓' if success else '✗'} | "
                  f"Dist: {min_distance:.2f}m")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained UAV navigation agent"
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model file (.pt)'
    )
    
    parser.add_argument(
        '--algorithm',
        type=str,
        choices=['td3', 'ppo'],
        default=None,
        help='Algorithm type (auto-detect from filename if not specified)'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=100,
        help='Number of evaluation episodes (default: 100)'
    )
    
    parser.add_argument(
        '--fog',
        type=str,
        default='0.4',
        help='Fog level for evaluation (default: 0.4)'
    )
    
    parser.add_argument(
        '--airsim-ip',
        type=str,
        default='127.0.0.1',
        help='AirSim server IP (default: 127.0.0.1)'
    )
    
    parser.add_argument(
        '--airsim-port',
        type=int,
        default=41451,
        help='AirSim server port (default: 41451)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='./eval_results',
        help='Output directory for results (default: ./eval_results)'
    )
    
    parser.add_argument(
        '--comprehensive',
        action='store_true',
        help='Run comprehensive evaluation with all fog levels'
    )
    
    args = parser.parse_args()
    
    # Auto-detect algorithm from model filename
    if args.algorithm is None:
        if 'td3' in args.model.lower():
            args.algorithm = 'td3'
        elif 'ppo' in args.model.lower():
            args.algorithm = 'ppo'
        else:
            print("ERROR: Could not auto-detect algorithm. Use --algorithm td3|ppo")
            sys.exit(1)
    
    # Load model
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model file not found: {args.model}")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"UAV NAVIGATION AGENT EVALUATION")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"Algorithm: {args.algorithm.upper()}")
    print(f"Episodes: {args.episodes}")
    print(f"Output: {args.output}")
    
    # Create environment
    env = AirSimLandscapeEnv(
        airsim_ip=args.airsim_ip,
        airsim_port=args.airsim_port
    )
    
    if not env.connect_to_simulator():
        print("ERROR: Could not connect to AirSim!")
        sys.exit(1)
    
    print(f"✓ Connected to AirSim simulator\n")
    
    # Load agent
    if args.algorithm == 'td3':
        agent = TD3Agent(state_dim=STATE_DIM, action_dim=ACTION_DIM)
        agent.load(str(model_path))
    else:
        agent = PPOAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM)
        agent.load(str(model_path))
    
    print(f"✓ Loaded {args.algorithm.upper()} agent from {args.model}\n")
    
    # Comprehensive evaluation
    if args.comprehensive:
        fog_levels = ['0.0', '0.1', '0.2', '0.3', '0.4']
        print(f"Running comprehensive evaluation across all fog levels...")
    else:
        fog_levels = [args.fog]
    
    try:
        for fog_level in fog_levels:
            # Set fog
            env.client.set_fog_density(float(fog_level))
            
            # Create metrics tracker
            metrics = EvaluationMetrics(args.algorithm, float(fog_level))
            
            # Evaluate
            if args.algorithm == 'td3':
                evaluate_td3(agent, env, metrics, args.episodes)
            else:
                evaluate_ppo(agent, env, metrics, args.episodes)
            
            # Generate results
            result_dir = os.path.join(args.output, f"fog_{fog_level}")
            metrics.save_datasets(result_dir)
            metrics.plot_results(result_dir)
            metrics.generate_report(result_dir)
        
        print(f"\n{'='*60}")
        print(f"✓ EVALUATION COMPLETE")
        print(f"{'='*60}")
        print(f"Results saved to: {args.output}")
        print(f"For LIME analysis, run:")
        print(f"  python lime_analysis.py --data {args.output}/fog_0.4")
        print(f"For SHAP analysis, run:")
        print(f"  python shap_analysis.py --data {args.output}/fog_0.4")
    
    finally:
        env.close()


if __name__ == '__main__':
    main()
