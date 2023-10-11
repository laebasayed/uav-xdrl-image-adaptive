"""
COMPLETE ENVIRONMENT WRAPPER
============================

File: airsim_env.py
Purpose: High-level environment interface combining AirSim client, custom landscape, 
         state extraction, and gym interface
Reference: Thesis Section 5.3 - Environment Implementation
          OpenAI Gym API

This is the main interface used by RL training scripts:
- Connects to custom UE4 landscape via AirSim
- Resets drone to start position
- Executes actions and collects observations
- Computes rewards
- Handles episode termination

Environment Flow:
    1. reset() → drone at [0, 0, 5], goal random in region
    2. step(action) → observe state + image, compute reward
    3. Check done conditions (goal, crash, bounds, max_steps)
    4. Repeat until episode ends
"""

import numpy as np
import gym
from gym import spaces
from typing import Tuple, Dict, Optional
import time
import math

from airsim_client import AirSimClient
from state_space import StateExtractor
from perception.image_adaptive import ImageAdaptiveModule


# ============================================================================
# ENVIRONMENT CONFIGURATION
# ============================================================================

# Environment parameters (merged from landscape_config.py)
LANDSCAPE_NAME = "NH_center"
LANDSCAPE_SIZE = 256  # meters, squared landscape
START_POSITION = [0.0, 0.0, 5.0]  # [x, y, z]
GOAL_REGION = {
    'x_min': -128,
    'x_max': 128,
    'y_min': -128,
    'y_max': 128,
    'z': 5.0
}
GOAL_CONSTRAINTS = {
    'approximate_distance': 90.0,  # meters
    'success_distance': 2.0,       # meters (goal reached threshold)
}
WORKSPACE = {
    'x': [-140, 140],
    'y': [-140, 140],
    'z': [0.5, 20],
    'max': [362.0],  # diagonal distance for normalization
}
EPISODE = {
    'max_steps': 300,
    'step_duration': 0.1,
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_random_goal_in_region():
    """Generate random goal position within goal region."""
    angle = np.random.uniform(0, 2 * np.pi)
    distance = GOAL_CONSTRAINTS['approximate_distance']
    
    goal_x = distance * np.cos(angle)
    goal_y = distance * np.sin(angle)
    
    # Clamp to region bounds
    goal_x = np.clip(goal_x, GOAL_REGION['x_min'], GOAL_REGION['x_max'])
    goal_y = np.clip(goal_y, GOAL_REGION['y_min'], GOAL_REGION['y_max'])
    
    goal_z = GOAL_REGION['z']
    return goal_x, goal_y, goal_z

def is_position_in_workspace(x, y, z):
    """Check if position is within workspace boundaries."""
    in_x = WORKSPACE['x'][0] <= x <= WORKSPACE['x'][1]
    in_y = WORKSPACE['y'][0] <= y <= WORKSPACE['y'][1]
    in_z = WORKSPACE['z'][0] <= z <= WORKSPACE['z'][1]
    return in_x and in_y and in_z

# ============================================================================
# CUSTOM LANDSCAPE ENVIRONMENT
# ============================================================================

class AirSimLandscapeEnv(gym.Env):
    """
    Gym environment wrapping custom AirSim landscape.
    
    Interactions:
        observation = env.reset()  # Start new episode
        observation, reward, done, info = env.step(action)
        env.close()
    
    State: 6D vector [x, y, distance, v_xy, v_z, omega_z] ∈ [-1, 1]^6
    Action: 3D vector [forward_vel, vertical_vel, yaw_rate] ∈ [-1, 1]^3
    
    Reference: Thesis Section 5.3 - Environment Implementation
              OpenAI Gym: https://gym.openai.com/
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        airsim_ip: str = "127.0.0.1",
        airsim_port: int = 41451,
        landscape_name: str = "NH_center",
        render_mode: Optional[str] = None,
        record_episodes: bool = False
    ):
        """
        Initialize environment connected to custom AirSim landscape.
        
        Args:
            airsim_ip: IP address of simulator
            airsim_port: Port number
            landscape_name: Custom landscape name in UE4 project
            render_mode: 'human' for visualization
            record_episodes: Save depth/RGB images for analysis
        """
        super(AirSimLandscapeEnv, self).__init__()
        
        # AirSim connection
        self.client = AirSimClient(
            ip=airsim_ip,
            port=airsim_port,
            vehicle_name="Drone1",
            landscape_name=landscape_name
        )
        
        # Environment reference
        self.state_extractor = None  # Will be created when goal is set
        
        # Goal & workspace parameters
        self.goal_position = None
        self.workspace_x = WORKSPACE['x']
        self.workspace_y = WORKSPACE['y']
        self.workspace_z = WORKSPACE['z']
        
        # Image-adaptive defogging module for perception
        self.image_adaptive = ImageAdaptiveModule(device='cpu')
        
        # Episode state
        self.current_step = 0
        self.max_steps = EPISODE['max_steps']
        self.episode_return = 0.0
        self.goal_position = None
        
        # Rendering
        self.render_mode = render_mode
        self.record_episodes = record_episodes
        self.episode_images = []
        
        # Gym spaces
        # Observation: 6D state (position, velocity, orientation)
        # Distance extracted from defogged depth image (not GPS)
        observation_dim = 6
        action_dim = 3  # [forward, vertical, yaw]
        
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(observation_dim,),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(action_dim,),
            dtype=np.float32
        )
        
        # Connection status
        self._connected = False
    
    # ================================================================
    # CONNECTION & INITIALIZATION
    # ================================================================
    
    def connect_to_simulator(self) -> bool:
        """
        Connect to AirSim with custom landscape.
        
        Must call before reset() or step().
        
        Returns:
            True if successful
        """
        if self.client.connect():
            self._connected = True
            print(f"✓ Connected to AirSim landscape: {self.config.env_name}")
            return True
        else:
            self._connected = False
            print("✗ Failed to connect to AirSim")
            return False
    
    def close(self):
        """Clean shutdown of environment."""
        if self._connected:
            self.client.disconnect()
            self._connected = False
    
    # ================================================================
    # ENVIRONMENT RESET
    # ================================================================
    
    def reset(self) -> np.ndarray:
        """
        Reset environment to start of new episode.
        
        Steps:
            1. Reset simulator to initial state
            2. Generate random goal in region
            3. Place drone at start [0, 0, 5]
            4. Initialize state extractor with goal
            5. Takeoff and stabilize
            6. Return initial observation
        
        Returns:
            observation: Initial 6D state vector
        
        Reference: Thesis Algorithm 3 - Episode Reset
        """
        if not self._connected:
            raise RuntimeError("Not connected to AirSim. Call connect_to_simulator() first.")
        
        # Reset simulator
        self.client.reset()
        time.sleep(0.5)  # Wait for reset to complete
        
        # Set random goal in landscape region
        self.goal_position = generate_random_goal_in_region()
        
        # Initialize state extractor with goal
        self.state_extractor = StateExtractor(self.goal_position)
        
        # Enable API control and arm drone
        self.client.enable_api_control()
        self.client.arm_drone()
        
        # Takeoff
        self.client.takeoff(duration=3.0)
        time.sleep(0.5)  # Stabilize
        
        # Reset episode counters
        self.current_step = 0
        self.episode_return = 0.0
        self.episode_images = []
        
        # Get initial observation
        observation = self._get_observation()
        
        return observation
    
    # ================================================================
    # STEP EXECUTION
    # ================================================================
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one step in the environment.
        
        Steps:
            1. Scale action to physical commands
            2. Execute in AirSim
            3. Get new state/sensors
            4. Compute reward
            5. Check termination conditions
            6. Return tuple (obs, reward, done, info)
        
        Args:
            action: [3] action in [-1, 1] space
        
        Returns:
            observation: [6] normalized state
            reward: float, computed from reward function
            done: bool, episode terminated?
            info: dict, additional debug info
        
        Reference: Thesis Algorithm 3 - Step Execution
                  Thesis Section 4.1 - Reward Function
        """
        if not self._connected:
            raise RuntimeError("Environment not connected to simulator.")
        
        # Step counter
        self.current_step += 1
        
        # Action scaling (from [-1, 1] to physical m/s)
        action = np.clip(action, -1.0, 1.0)
        
        vx = action[0] * 5.0        # Forward: ±5 m/s
        vz = action[1] * 2.0        # Vertical: ±2 m/s
        yaw_rate = action[2] * (np.pi/2)  # Yaw: ±90°/s
        
        # Execute velocity command
        self.client.set_velocity_command(
            vx=vx,
            vy=0.0,  # No lateral movement (Y = 0)
            vz=vz,
            yaw_rate=yaw_rate,
            duration=0.1  # 100ms command
        )
        
        # Allow command to execute
        time.sleep(0.05)
        
        # Get new observation
        observation = self._get_observation()
        
        # Compute reward
        reward = self._compute_reward(observation, action)
        self.episode_return += reward
        
        # Check termination conditions
        done, termination_info = self._check_done()
        
        # Build info dict
        info = {
            'step': self.current_step,
            'action': action,
            'terminated_by': termination_info,
            'episode_return': self.episode_return,
            'goal': self.goal_position
        }
        
        return observation, reward, done, info
    
    # ================================================================
    # OBSERVATION & REWARD
    # ================================================================
    
    def _get_observation(self) -> np.ndarray:
        """
        Get 6D normalized state observation.
        
        Pipeline (Thesis Figure 5.2 + Section 5.4):
            1. Capture raw foggy depth from AirSim [256, 256]
            2. Defog using CNN-PP + 6 DIP filters → clear depth [256, 256]
            3. Extract "visible distance to goal" from defogged depth
               (not GPS - based on what drone can actually see)
            4. Extract kinematic state from sensors
            5. Return 6D state: [x, y, distance_visible, v_xy, v_z, omega_z]
        
        Returns:
            observation: [6] normalized state in [-1, 1]
            
        State components:
            [x, y, distance_to_goal, v_xy, v_z, omega_z]
        
        Reference: Thesis Algorithm 3 - Observation Collection
                  Thesis Section 4.1 - State Vector
                  Thesis Section 5.4 - Defogging Integration
        """
        # ================================================================
        # STEP 1: Capture and Defog Raw Depth Image
        # ================================================================
        
        depth_foggy = self.client.get_depth_image()  # [256, 256] uint8
        
        if depth_foggy is not None:
            # Defog using CNN-PP + DIP filters
            depth_defogged, params = self.image_adaptive.process(
                depth_foggy,
                predict=True
            )
            # Output: depth_defogged [256, 256] clear, params [8]
        else:
            # Fallback if depth capture fails
            depth_defogged = None
        
        # ================================================================
        # STEP 2: Extract Visible Distance from Defogged Depth
        # ================================================================
        
        if depth_defogged is not None:
            # Extract "visible distance to goal" from center region
            # (looking in forward direction where goal typically is)
            h, w = depth_defogged.shape
            
            # Center region: middle 50% of width, middle 30% of height
            # (where agent looks forward toward goal)
            center_w_start = w // 4
            center_w_end = 3 * w // 4
            center_h_start = h // 3
            center_h_end = 2 * h // 3
            
            center_region = depth_defogged[center_h_start:center_h_end, 
                                         center_w_start:center_w_end]
            
            # Use mean depth in center region as visible distance
            # This represents "how far can the drone navigate forward"
            visible_distance = np.mean(center_region)  # [0, 255]
            
            # Normalize visible distance to physical range [0, 362]
            # (assuming 255 corresponds to max diagonal distance)
            physical_distance = (visible_distance / 255.0) * 362.0
        else:
            # Fallback: use GPS distance if defogging fails
            pos_x, pos_y, _ = self.client.get_position()
            dx = self.goal_position[0] - pos_x
            dy = self.goal_position[1] - pos_y
            physical_distance = np.sqrt(dx**2 + dy**2)
        
        # ================================================================
        # STEP 3: Extract Kinematic State from Sensors
        # ================================================================
        
        # Get position from AirSim
        pos_x, pos_y, pos_z = self.client.get_position()
        
        # Get velocity from AirSim
        vel_x, vel_y, vel_z = self.client.get_velocity()
        
        # Get orientation for yaw rate
        ori = self.client.get_orientation()
        omega_z = ori.get('yaw', 0.0)  # Yaw rate
        
        # ================================================================
        # STEP 4: Construct State with Defogged Distance
        # ================================================================
        
        # Build state using defogged distance (not GPS distance)
        state_raw = np.array([
            pos_x,                  # X position (meters)
            pos_y,                  # Y position (meters)
            physical_distance,      # VISIBLE distance from defogged image
            np.sqrt(vel_x**2 + vel_y**2),  # Horizontal velocity magnitude
            vel_z,                  # Vertical velocity
            omega_z                 # Yaw rate
        ], dtype=np.float32)
        
        # Normalize state to [-1, 1]
        state = np.zeros_like(state_raw)
        state[0] = 2 * (state_raw[0] - (-256)) / (256 - (-256)) - 1  # x
        state[1] = 2 * (state_raw[1] - (-256)) / (256 - (-256)) - 1  # y
        state[2] = 2 * (state_raw[2] - 0) / 362 - 1                  # distance
        state[3] = 2 * (state_raw[3] - 0) / 5.0 - 1                  # v_xy
        state[4] = 2 * (state_raw[4] - (-2)) / 4 - 1                 # v_z
        state[5] = 2 * (state_raw[5] - (-math.pi)) / (2*math.pi) - 1 # omega_z
        
        # Clip to ensure [-1, 1] range
        state = np.clip(state, -1.0, 1.0).astype(np.float32)
        
        return state
    
    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """
        Compute reward from state and action.
        
        Reward function (Thesis Section 4.1, Eq. 4.4):
            r = 0.4 * r_distance + 0.3 * r_attitude + 0.3 * r_action
        
        Where:
            r_distance: -distance_to_goal (negative = move closer = reward)
            r_attitude: Penalize excessive tilt
            r_action: Penalize extreme actions
        
        Args:
            state: [6] normalized observation
            action: [3] action taken
        
        Returns:
            reward: float scalar
        
        Reference: Thesis Equation 4.4 - Reward Function
        """
        # Denormalize state to get actual values
        state_raw = self.state_extractor.denormalize_state(state)
        
        distance_to_goal = state_raw[2]  # Component 2 is distance
        
        # Distance reward: negative, scaled
        max_distance = 362.0  # Diagonal of 256×256 landscape
        r_distance = -(distance_to_goal / max_distance)
        
        # Attitude penalty: we're not directly visible in state
        # Use approximate tilt from velocity patterns
        r_attitude = -np.mean(np.abs(action[:2])) * 0.1  # Small penalty for aggressive maneuvers
        
        # Action penalty: penalize large actions
        r_action = -np.mean(np.abs(action)) * 0.05
        
        # Terminal rewards (added in _check_done)
        
        # Weighted combination
        reward = (
            0.4 * r_distance +
            0.3 * r_attitude +
            0.3 * r_action
        )
        
        return float(reward)
    
    def _check_done(self) -> Tuple[bool, str]:
        """
        Check episode termination conditions.
        
        Terminal conditions:
            1. Goal reached (distance < 2m)
            2. Crashed (collision detected)
            3. Out of bounds (beyond workspace)
            4. Max steps exceeded
        
        Returns:
            done: bool
            reason: str explanation
        
        Reference: Thesis Section 3.3 - Termination Conditions
        """
        # Get current position
        pos_x, pos_y, pos_z = self.client.get_position()
        
        # 1. Check goal reached
        if self.goal_position:
            goal_x, goal_y, goal_z = self.goal_position
            dist_to_goal = np.sqrt((pos_x - goal_x)**2 + (pos_y - goal_y)**2)
            
            if dist_to_goal < GOAL_CONSTRAINTS['success_distance']:
                return True, "goal_reached"
        
        # 2. Check collision
        collision = self.client.get_collision_info()
        if collision['has_collided']:
            return True, "crashed"
        
        # 3. Check workspace bounds
        if not is_position_in_workspace(pos_x, pos_y, pos_z):
            return True, "out_of_bounds"
        
        # 4. Check max steps
        if self.current_step >= self.max_steps:
            return True, "max_steps_exceeded"
        
        return False, "running"
    
    # ================================================================
    # RENDERING & VISUALIZATION
    # ================================================================
    
    def render(self):
        """Render environment visualization."""
        if self.render_mode == 'human':
            # Capture depth and RGB images from landscape
            depth = self.client.get_depth_image()
            rgb = self.client.get_rgb_image()
            
            # Could save or display here
            if self.record_episodes and depth is not None:
                self.episode_images.append({
                    'step': self.current_step,
                    'depth': depth,
                    'rgb': rgb
                })
    
    # ================================================================
    # EPISODE STATISTICS
    # ================================================================
    
    def get_episode_summary(self) -> Dict:
        """Get summary statistics for completed episode."""
        return {
            'total_steps': self.current_step,
            'total_reward': self.episode_return,
            'avg_reward_per_step': self.episode_return / self.current_step if self.current_step > 0 else 0,
            'goal_position': self.goal_position,
            'images_recorded': len(self.episode_images)
        }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("AIRSIM CUSTOM LANDSCAPE ENVIRONMENT TEST")
    print("="*70)
    
    # Create environment
    env = AirSimLandscapeEnv(
        airsim_ip="127.0.0.1",
        airsim_port=41451,
        landscape_name="NH_center",
        render_mode='human'
    )
    
    # Connect to simulator
    print("\n1. Connecting to AirSim with custom landscape...")
    if not env.connect_to_simulator():
        print("Failed to connect. Make sure AirSim is running.")
        exit(1)
    
    # Run one episode
    print("\n2. Starting episode...")
    obs = env.reset()
    print(f"Initial observation: {obs}")
    print(f"Goal position: {env.goal_position}")
    
    # Take a few steps
    print("\n3. Executing actions...")
    for step in range(10):
        action = env.action_space.sample()  # Random action
        obs, reward, done, info = env.step(action)
        
        print(f"Step {step}: reward={reward:.4f}, done={done}")
        
        if done:
            print(f"Episode ended: {info['terminated_by']}")
            break
    
    # Summary
    print("\n4. Episode Summary:")
    summary = env.get_episode_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # Cleanup
    env.close()
    
    print(f"\n{'='*70}\n")
