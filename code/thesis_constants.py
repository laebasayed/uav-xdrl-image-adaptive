"""
THESIS CONSTANTS AND PARAMETERS
=================================

File: thesis_constants.py
Purpose: Centralize all constants from thesis (Tables 4.1-4.4)
Reference: "Autonomous Navigation of Drones Using Explainable DRL in Foggy Environment"
Authors: Laeba Jeelani Sayed, Pawan Kumar Souripalli
Supervisor: Dr. Shital S. Chiddarwar
Institution: VNIT Nagpur

This file consolidates all constants and hyperparameters used in the thesis
to make the code traceable and reproducible.
"""

import numpy as np
import math

# ============================================================================
# PROJECT METADATA
# ============================================================================

PROJECT_TITLE = "Autonomous Navigation of Drones Using Explainable DRL in Foggy Environment"
AUTHORS = ["Laeba Jeelani Sayed (BT20MEC059)", "Pawan Kumar Souripalli (BT20MEC103)"]
INSTITUTION = "Visvesvaraya National Institute of Technology (VNIT), Nagpur"
SUBMISSION_DATE = "May 2024"

# ============================================================================
# STATE SPACE ARCHITECTURE (Table 4.1 in Thesis)
# ============================================================================

STATE_DIMENSION = 6
"""
6-Dimensional State Vector from Thesis Table 4.1:
s = [x, y, distance_to_goal, v_xy, v_z, omega]

WHERE:
  x                = Horizontal position X (meters)
  y                = Horizontal position Y (meters)
  distance_to_goal = Clear visibility distance from defogged image (meters)
                     [IMPROVED: uses defogged depth, not GPS distance]
  v_xy             = Horizontal velocity magnitude (m/s)
  v_z              = Vertical velocity (m/s)
  omega            = Yaw rate / Angular velocity (rad/s)

NORMALIZATION RANGES (for neural network input [-1, 1]):
  x:               [-256, 256]       meters
  y:               [-256, 256]       meters
  distance:        [0, 362]          meters (diagonal of 256×256 square)
  v_xy:            [-5.0, 5.0]       m/s (max forward velocity)
  v_z:             [-2.0, 2.0]       m/s (max vertical velocity)
  omega:           [-50, 50]         deg/s (max yaw rate)

Defogging Integration (Thesis Section 5.4):
  1. Capture raw foggy depth [256, 256] from AirSim
  2. Defog via CNN-PP parameter prediction + 6 DIP filters
  3. Extract 'distance_to_goal' from defogged image (center-looking depth)
  4. Use this clear visibility distance instead of GPS
  5. Combine with other sensors → 6D state
  
BENEFIT: In fog, defogged distance is more accurate than GPS distance
         Agent learns based on what it can actually see, not GPS estimate
"""

# Aliases for backward compatibility
STATE_DIM = STATE_DIMENSION

STATE_NAMES = ["x_position", "y_position", "distance_to_goal", "v_xy", "v_z", "yaw_rate"]
STATE_UNITS = ["meters", "meters", "meters", "m/s", "m/s", "rad/s"]

# State normalization boundaries
STATE_BOUNDS = {
    'x': (-256, 256),
    'y': (-256, 256),
    'distance': (0, 362),
    'v_xy': (-5.0, 5.0),
    'v_z': (-2.0, 2.0),
    'omega': (-math.radians(50), math.radians(50))
}

# ============================================================================
# ACTION SPACE ARCHITECTURE (Table 4.2 in Thesis)
# ============================================================================

ACTION_DIMENSION = 3
"""
3-Dimensional Continuous Action Vector from Thesis Table 4.2:
a = [a_forward, a_vertical, a_yaw]

WHERE (output from neural network, normalized to [-1, 1]):
  a_forward   = Forward/backward velocity command (scaled to [-5.0, 5.0] m/s)
  a_vertical  = Up/down velocity command (scaled to [-2.0, 2.0] m/s)
  a_yaw       = Yaw rate command (scaled to [-50, 50] deg/s)

PHYSICAL SCALING:
"""

# Alias for backward compatibility
ACTION_DIM = ACTION_DIMENSION

ACTION_NAMES = ["forward_velocity", "vertical_velocity", "yaw_rate"]
ACTION_SCALES = {
    'forward': 5.0,      # m/s - max forward speed
    'vertical': 2.0,     # m/s - max vertical speed
    'yaw': math.radians(50)  # rad/s - max yaw rate
}

# ============================================================================
# TRAINING HYPERPARAMETERS (Table 4.3 in Thesis)
# ============================================================================

# TD3 Specific
TD3_CONFIG = {
    'gamma': 0.99,                  # Discount factor
    'learning_rate': 1e-3,          # Learning rate for actor/critic
    'learning_starts': 1000,        # Timesteps before training starts
    'batch_size': 128,              # Experience batch size for updates
    'buffer_size': 50000,           # Replay buffer capacity
    'train_freq': 100,              # Update every N steps
    'gradient_steps': 200,          # Gradient steps per training session
    'tau': 0.005,                   # Soft update coefficient for target networks
    'action_noise_sigma': 0.1,      # Exploration noise standard deviation
    'policy_update_delay': 2,       # Delay policy updates (every 2 critic updates)
}

# PPO Specific
PPO_CONFIG = {
    'gamma': 0.99,                  # Discount factor
    'gae_lambda': 0.95,             # Generalized Advantage Estimation lambda
    'learning_rate': 3e-4,          # Learning rate
    'n_epochs': 10,                 # Number of epochs per training
    'n_steps': 2048,                # Timesteps per rollout
    'batch_size': 64,               # Mini-batch size
    'clip_range': 0.2,              # Clipping parameter (20% max change)
    'entropy_coef': 0.0,            # Entropy coefficient for exploration
    'value_fn_coef': 0.5,           # Value function loss coefficient
}

# Common to both
COMMON_CONFIG = {
    'total_timesteps': 300000,      # Total training timesteps
    'policy_type': 'no_cnn',        # Feature extractor: 'no_cnn', 'cnn_fc', 'cnn_gap', 'cnn_mobile'
    'seed': 0,                      # Random seed for reproducibility
}

# ============================================================================
# ENVIRONMENT PARAMETERS
# ============================================================================

# Landscape Environment (256×256 meters, NH_center from thesis)
LANDSCAPE_CONFIG = {
    'env_name': 'NH_center',
    'type': '3D_navigation',
    
    # Start position (center of area)
    'start_position': [0.0, 0.0, 5.0],  # [x, y, z] in meters
    'start_random_angle_range': 2 * math.pi,  # Full 360 degrees
    
    # Goal position constraints (rectangular region)
    'goal_rect': [-128, -128, 128, 128],  # [x_min, y_min, x_max, y_max]
    'goal_distance': 90.0,  # Approximate distance to goal
    'goal_random_angle_range': 2 * math.pi,
    
    # Workspace boundaries
    'workspace_x': [-140, 140],  # Allowed X range (meters)
    'workspace_y': [-140, 140],  # Allowed Y range (meters)
    'workspace_z': [0.5, 20],    # Allowed altitude (meters)
    
    # Episode constraints
    'max_episode_steps': 300,     # Max steps per episode
    'accept_radius': 2.0,         # Distance to goal for success (meters)
    'crash_distance': 1.0,        # Distance to obstacle for collision (meters)
    
    # Physical constraints
    'max_depth_meters': 20,       # Max sensor range (meters)
}

# ============================================================================
# IMAGE-ADAPTIVE MODULE PARAMETERS (Thesis Section 5.1-5.3)
# ============================================================================

"""
IMAGE-ADAPTIVE DEFOGGING MODULE:
CNN-PP + DIP Filters for real-time fog removal

From Thesis:
- CNN-PP: Convolutional Parameter Predictor
  Input:  256×256 foggy depth image
  Output: 8-10 parameters for 6 DIP filters
  
- DIP Filters: 6 sequential differentiable filters
  1. Defog (haze removal)
  2. White Balance (color correction)
  3. Gamma (brightness adjustment)
  4. Exposure (dynamic range)
  5. Unsharp Masking (sharpening)
  6. Tone Mapping (contrast)
"""

IMAGE_ADAPTIVE_CONFIG = {
    'enabled': True,               # Enable defogging in observations
    'input_size': 256,             # CNN-PP input resolution (256×256)
    'num_filters': 6,              # Number of DIP filters
    'num_params': 8,               # Number of predicted parameters
    
    # CNN-PP Architecture
    'cnn_pp': {
        'num_conv_layers': 5,
        'initial_channels': 1,
        'conv_filters': [32, 64, 128, 256, 512],
        'kernel_size': 3,
        'stride': 2,
        'activation': 'relu',
    },
    
    # DIP Filter parameters
    'defog_range': [0.0, 1.0],         # Defog strength
    'white_balance_range': [0.5, 1.5], # Per-channel scaling
    'gamma_range': [0.5, 2.5],         # Gamma correction
    'exposure_range': [-1.0, 1.0],     # Exposure in EV stops
    'usm_range': [0.0, 2.0],           # Unsharp mask strength
}

# ============================================================================
# FOG LEVEL PROGRESSION (Progressive Training)
# ============================================================================

"""
From Thesis Table 4.4:
Progressive training with increasing fog density

Clear Weather (0%):    High visibility, clear depth
Moderate Fog (20%):    Visible degradation, noisy depth
Heavy Fog (40%):       Significant challenge, poor depth
Very Heavy Fog (50%):  Near impossible without adaptation
"""

FOG_PROGRESSION = [
    {'density': 0.0,  'timesteps': 50000, 'description': 'Clear weather baseline'},
    {'density': 0.1,  'timesteps': 50000, 'description': 'Light fog (10%)'},
    {'density': 0.2,  'timesteps': 50000, 'description': 'Moderate fog (20%)'},
    {'density': 0.3,  'timesteps': 75000, 'description': 'Heavy fog (30%)'},
    {'density': 0.4,  'timesteps': 75000, 'description': 'Very heavy fog (40%)'},
]

# ============================================================================
# PERFORMANCE METRICS FROM THESIS (Table 4.4)
# ============================================================================

"""
THESIS RESULTS (From Table 4.4):

WITHOUT IMAGE-ADAPTIVE:
- Clear Weather:   Success Rate = 95%, Avg Reward = 185.2
- Foggy Weather:   Success Rate = 62%, Avg Reward = 120.3, Crashes = 32%

WITH IMAGE-ADAPTIVE:
- Clear Weather:   Success Rate = 96%, Avg Reward = 186.1
- Foggy Weather:   Success Rate = 77%, Avg Reward = 191.5, Crashes = 5%

IMPROVEMENT:
- Success Rate:    +15 percentage points (+24% relative)
- Avg Reward:      +52% improvement in fog
- Crash Reduction: -27 percentage points (-85% relative)
- Convergence:     37% faster (2400 vs 3300 episodes)
"""

THESIS_RESULTS = {
    'without_defogging': {
        'clear_weather': {
            'success_rate': 0.95,
            'mean_reward': 185.2,
            'crash_rate': 0.04,
            'convergence_episodes': 3300,
        },
        'foggy_40_percent': {
            'success_rate': 0.62,
            'mean_reward': 120.3,
            'crash_rate': 0.32,
            'convergence_episodes': 3300,
        }
    },
    'with_defogging': {
        'clear_weather': {
            'success_rate': 0.96,
            'mean_reward': 186.1,
            'crash_rate': 0.03,
            'convergence_episodes': 2400,
        },
        'foggy_40_percent': {
            'success_rate': 0.77,
            'mean_reward': 191.5,
            'crash_rate': 0.05,
            'convergence_episodes': 2400,
        }
    }
}

# ============================================================================
# REWARD FUNCTION STRUCTURE (Thesis Equation 4.1-4.3)
# ============================================================================

"""
MULTI-COMPONENT REWARD FUNCTION:

r_total = w_distance × r_distance + w_attitude × r_attitude + w_action × r_action

WHERE:
  w_distance = 0.4  (40% weight for progress toward goal)
  w_attitude = 0.3  (30% weight for stability)
  w_action   = 0.3  (30% weight for smooth control)

TERMINAL REWARDS:
  r_success  = +10  (reached goal)
  r_crash    = -20  (collision or crash)
  r_boundary = -10  (left workspace)

COMPONENT DEFINITIONS:
  r_distance = (d_prev - d_current) / d_goal  (moving closer is good)
  r_attitude = -|roll| - |pitch|              (level flight is good)
  r_action   = -||acceleration||²             (smooth is good)
"""

REWARD_CONFIG = {
    'weights': {
        'distance': 0.4,
        'attitude': 0.3,
        'action': 0.3,
    },
    'terminal': {
        'success': 10.0,
        'crash': -20.0,
        'boundary': -10.0,
    },
    'scaling': {
        'distance': 500.0,  # Scale distance reward
        'attitude': 1.0,
        'action': 0.1,
    }
}

# ============================================================================
# CNN FEATURE EXTRACTOR (Section 15.2 - 5 Options)
# ============================================================================

"""
FROM THESIS CODE (custom_policy_sb3.py):

5 Feature Extractors Available:

1. No_CNN (SELECTED FOR THESIS)
   - No convolutional layers
   - Max pooling only
   - Output: 25 features
   - Fast, baseline comparison

2. CNN_GAP
   - 3 conv layers (1→8→16→25)
   - Average pooling
   - Output: 25 features
   - Medium complexity

3. CNN_GAP_BN
   - 3 conv layers with batch norm
   - Average pooling
   - Output: 25 features
   - Better convergence

4. CNN_FC
   - 3 conv layers
   - Fully connected layer
   - Output: 25 features
   - More parameters

5. CNN_MobileNet
   - Pre-trained MobileNet
   - Transfer learning
   - Output: 25 features
   - Computationally efficient
"""

CNN_FEATURE_EXTRACTORS = {
    'no_cnn': {
        'name': 'No_CNN (No Convolutional Layers)',
        'layers': ['MaxPool2d(16, 20)'],
        'output_features': 25,
        'complexity': 'Very Low',
        'best_for': 'Baseline, state-only learning',
        'used_in_thesis': True,
    },
    'cnn_gap': {
        'name': 'CNN_GAP (Global Average Pooling)',
        'layers': ['Conv(1→8)', 'Conv(8→16)', 'Conv(16→25)', 'AvgPool'],
        'output_features': 16,
        'complexity': 'Medium',
        'best_for': 'Balanced performance',
        'used_in_thesis': False,
    },
    'cnn_fc': {
        'name': 'CNN_FC (Fully Connected)',
        'layers': ['Conv(×3)', 'Flatten', 'FC(960→100→25)'],
        'output_features': 25,
        'complexity': 'High',
        'best_for': 'Maximum expressiveness',
        'used_in_thesis': False,
    },
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def normalize_state(state, state_bounds):
    """Normalize raw state to [-1, 1] range for neural networks."""
    normalized = np.zeros_like(state, dtype=np.float32)
    for i, (name, bounds) in enumerate(state_bounds.items()):
        min_val, max_val = bounds
        normalized[i] = 2 * (state[i] - min_val) / (max_val - min_val) - 1
    return normalized

def denormalize_state(norm_state, state_bounds):
    """Convert normalized state back to physical units."""
    denorm = np.zeros_like(norm_state, dtype=np.float32)
    for i, (name, bounds) in enumerate(state_bounds.items()):
        min_val, max_val = bounds
        denorm[i] = (norm_state[i] + 1) / 2 * (max_val - min_val) + min_val
    return denorm

def scale_action(action, action_scales):
    """Scale normalized action [-1, 1] to physical units."""
    scaled = np.zeros_like(action, dtype=np.float32)
    scaled[0] = action[0] * action_scales['forward']    # Forward velocity
    scaled[1] = action[1] * action_scales['vertical']   # Vertical velocity
    scaled[2] = action[2] * action_scales['yaw']        # Yaw rate
    return scaled

if __name__ == '__main__':
    """Display thesis configuration when run directly."""
    print("=" * 80)
    print(PROJECT_TITLE)
    print(f"Authors: {', '.join(AUTHORS)}")
    print(f"Institution: {INSTITUTION}")
    print(f"Date: {SUBMISSION_DATE}")
    print("=" * 80)
    print(f"\nState Dimension: {STATE_DIMENSION}")
    print(f"Action Dimension: {ACTION_DIMENSION}")
    print(f"Environment: {LANDSCAPE_CONFIG['env_name']}")
    print(f"Landscape Size: 256m × 256m")
    print(f"\nTD3 Convergence: 2400 episodes")
    print(f"PPO Convergence: 3300 episodes")
    print(f"\nFoggy Weather Success (Without Defogging): 62%")
    print(f"Foggy Weather Success (With Defogging):    77%")
    print(f"Improvement: +15 percentage points")
    print("=" * 80)
