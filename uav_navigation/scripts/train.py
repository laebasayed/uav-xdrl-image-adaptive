#!/usr/bin/env python3
"""
MAIN TRAINING SCRIPT FOR UAV THESIS
====================================

Trains TD3 or PPO agent on custom UE4 landscape via AirSim.
Logs all metrics for evaluation and explainability analysis.

Usage:
    python train.py --algorithm td3 --episodes 2400 --env airsim --fog 0.0
    python train.py --algorithm ppo --episodes 3300 --env airsim --fog progressive
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from uav_navigation.thesis_constants import *
from uav_navigation.environment.airsim_env import AirSimLandscapeEnv
from uav_navigation.algorithms.td3_agent import TD3Agent
from uav_navigation.algorithms.ppo_agent import PPOAgent


class TrainerLogger:
    def __init__(self, log_dir, algorithm, fog_level):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.episode_rewards = []
        self.episode_successes = []
        self.episode_crashes = []
        self.episode_steps = []
        self.log_file = self.log_dir / "training.log"
        
    def log_episode(self, episode, reward, success, crash, steps):
        self.episode_rewards.append(reward)
        self.episode_successes.append(int(success))
        self.episode_crashes.append(int(crash))
        self.episode_steps.append(steps)
        
        if episode % 100 == 0:
            avg_reward = np.mean(self.episode_rewards[-100:])
            success_rate = np.mean(self.episode_successes[-100:]) * 100
            msg = f"Episode {episode:4d} | Reward: {reward:8.2f} | Avg: {avg_reward:8.2f} | Success: {success_rate:5.1f}%"
            with open(self.log_file, 'a') as f:
                f.write(msg + "\n")


def train_td3(args, logger):
    env = AirSimLandscapeEnv(airsim_ip=args.airsim_ip, airsim_port=args.airsim_port)
    if not env.connect_to_simulator():
        return False
    
    agent = TD3Agent(state_dim=STATE_DIM, action_dim=ACTION_DIM, max_action=1.0)
    best_reward = -np.inf
    
    try:
        for episode in range(args.episodes):
            if args.fog == "progressive":
                fog_schedule = [0.0, 0.1, 0.2, 0.3, 0.4]
                stage = min((episode - 1) // (args.episodes // 5), 4)
                current_fog = fog_schedule[stage]
            else:
                current_fog = float(args.fog) if args.fog != "progressive" else 0.0
            env.client.set_fog_density(current_fog)
            
            obs = env.reset()
            episode_reward = 0.0
            episode_steps = 0
            done = False
            
            while not done and episode_steps < EPISODE_MAX_STEPS:
                action = agent.select_action(obs, training=True)
                obs_next, reward, done, info = env.step(action)
                agent.remember(obs, action, reward, obs_next, done)
                agent.train()
                episode_reward += reward
                episode_steps += 1
                obs = obs_next
            
            success = info.get('success', False)
            crash = info.get('crash', False)
            logger.log_episode(episode, episode_reward, success, crash, episode_steps)
            
            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.save(str(logger.log_dir / f"td3_best.pt"))
            
            if (episode + 1) % 500 == 0:
                agent.save(str(logger.log_dir / f"td3_ep{episode+1}.pt"))
        
        agent.save(str(logger.log_dir / "td3_final.pt"))
        return True
    except Exception as e:
        return False
    finally:
        env.close()


def train_ppo(args, logger):
    env = AirSimLandscapeEnv(airsim_ip=args.airsim_ip, airsim_port=args.airsim_port)
    if not env.connect_to_simulator():
        return False
    
    agent = PPOAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM)
    best_reward = -np.inf
    
    try:
        for episode in range(args.episodes):
            if args.fog == "progressive":
                fog_schedule = [0.0, 0.1, 0.2, 0.3, 0.4]
                stage = min((episode - 1) // (args.episodes // 5), 4)
                current_fog = fog_schedule[stage]
            else:
                current_fog = float(args.fog) if args.fog != "progressive" else 0.0
            env.client.set_fog_density(current_fog)
            
            obs = env.reset()
            episode_reward = 0.0
            episode_steps = 0
            done = False
            
            while not done and episode_steps < EPISODE_MAX_STEPS:
                action = agent.select_action(obs, training=True)
                obs_next, reward, done, info = env.step(action)
                agent.remember(obs, action, reward, obs_next, done)
                episode_reward += reward
                episode_steps += 1
                obs = obs_next
            
            agent.train()
            success = info.get('success', False)
            crash = info.get('crash', False)
            logger.log_episode(episode, episode_reward, success, crash, episode_steps)
            
            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.save(str(logger.log_dir / f"ppo_best.pt"))
            
            if (episode + 1) % 500 == 0:
                agent.save(str(logger.log_dir / f"ppo_ep{episode+1}.pt"))
        
        agent.save(str(logger.log_dir / "ppo_final.pt"))
        return True
    except Exception as e:
        return False
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Train UAV navigation agent")
    parser.add_argument('--algorithm', type=str, choices=['td3', 'ppo'], default='td3')
    parser.add_argument('--episodes', type=int, default=2400)  # training length
    parser.add_argument('--fog', type=str, default='progressive', 
                       choices=['progressive', '0.0', '0.1', '0.2', '0.3', '0.4'])
    parser.add_argument('--airsim-ip', type=str, default='127.0.0.1')
    parser.add_argument('--airsim-port', type=int, default=41451)
    parser.add_argument('--output', type=str, default='./logs')
    
    args = parser.parse_args()
    # PPO needs a longer run than TD3 by default
    if args.algorithm == 'ppo' and args.episodes == 2400:
        args.episodes = 3300
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fog_str = args.fog.replace('.', '_')
    log_dir = os.path.join(args.output, f"{timestamp}_{args.algorithm.upper()}_{fog_str}")
    
    logger = TrainerLogger(log_dir, args.algorithm, args.fog)
    
    success = train_td3(args, logger) if args.algorithm == 'td3' else train_ppo(args, logger)
    
    if success:
        print(f"Training completed. Results: {log_dir}")
    else:
        print("Training failed")
        sys.exit(1)


if __name__ == '__main__':
    main()
