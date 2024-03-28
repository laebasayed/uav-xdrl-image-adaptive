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

from .airsim_client import AirSimClient
from .state_space import StateExtractor
from ..perception.image_adaptive import ImageAdaptiveModule

# Constants come from the SCES publication tables (see thesis_constants.py).
from ..thesis_constants import (
    LANDSCAPE_SIDE,
    SIMULATION_PARAMETERS,
    REWARD,
)

MAX_VELOCITY_HORIZONTAL = SIMULATION_PARAMETERS["max_velocity_horizontal"]
MAX_VELOCITY_VERTICAL = SIMULATION_PARAMETERS["max_velocity_vertical"]
MAX_YAW_RATE = SIMULATION_PARAMETERS["max_yaw_rate"]
CRASH_DISTANCE = SIMULATION_PARAMETERS["crash_distance"]

K1 = REWARD["k1_distance"]
K2 = REWARD["k2_state"]
K3 = REWARD["k3_obstacle"]
K4 = REWARD["k4_action"]
OBSTACLE_SCALE = REWARD["obstacle_scale"]
MAX_YAW_ERROR_DEG = REWARD["max_yaw_error"]


def _wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians into (-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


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
    
    State: 6D vector [distance_to_goal, relative_z_pose, relative_yaw,
                      linear_velocity_xy, linear_velocity_z, yaw_rate] in [-1, 1]^6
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
        reward = self._compute_reward(action)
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
        Get the 6D normalised state observation.

        State vector, following the six quantities the trained agent was
        analysed over in the explainability study (SCES Table V):

            [distance_to_goal, relative_z_pose, relative_yaw,
             linear_velocity_xy, linear_velocity_z, angular_velocity_yawrate]

        All six are geometric or kinematic, taken from the AirSim state and the
        goal position. The defogged depth image is not part of the state; it is
        used for the obstacle-clearance term of the reward (see _compute_reward)
        and kept in self.last_visibility for logging and the fog study.

        Returns:
            observation: [6] state normalised to [-1, 1]
        """
        # ---------------- perception: defog the depth image ----------------
        depth_foggy = self.client.get_depth_image()  # [256, 256] uint8

        visibility = None
        if depth_foggy is not None:
            depth_defogged, params = self.image_adaptive.process(depth_foggy, predict=True)
            if depth_defogged is not None:
                visibility = self._visible_distance(depth_defogged)

        # ---------------- geometry ----------------
        pos_x, pos_y, pos_z = self.client.get_position()
        vel_x, vel_y, vel_z = self.client.get_velocity()
        ori = self.client.get_orientation()

        goal_x, goal_y, goal_z = self.goal_position
        dx = goal_x - pos_x
        dy = goal_y - pos_y

        distance_to_goal = math.sqrt(dx ** 2 + dy ** 2)
        relative_z = goal_z - pos_z
        relative_yaw = _wrap_to_pi(math.atan2(dy, dx) - ori.get("yaw", 0.0))

        state_phys = np.array([
            distance_to_goal,
            relative_z,
            relative_yaw,
            math.sqrt(vel_x ** 2 + vel_y ** 2),
            vel_z,
            ori.get("yaw_rate", 0.0),
        ], dtype=np.float32)

        # ---------------- normalise to [-1, 1] ----------------
        state = np.empty(6, dtype=np.float32)
        state[0] = normalize(state_phys[0], 0.0, np.sqrt(2.0) * LANDSCAPE_SIDE)
        state[1] = normalize(state_phys[1], -20.0, 20.0)
        state[2] = normalize(state_phys[2], -math.pi, math.pi)
        state[3] = normalize(state_phys[3], 0.0, MAX_VELOCITY_HORIZONTAL)
        state[4] = normalize(state_phys[4], -MAX_VELOCITY_VERTICAL, MAX_VELOCITY_VERTICAL)
        state[5] = normalize(state_phys[5], -math.radians(MAX_YAW_RATE),
                             math.radians(MAX_YAW_RATE))

        # The defogged visibility is what the drone can actually see; it is
        # reported alongside the state for logging and for the fog study.
        self.last_visibility = visibility

        return np.clip(state, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def _visible_distance(depth_defogged: np.ndarray) -> float:
        """Mean clear depth in the forward-looking centre region, in metres."""
        h, w = depth_defogged.shape
        centre = depth_defogged[h // 3: 2 * h // 3, w // 4: 3 * w // 4]
        return float(np.mean(centre) / 255.0 * (np.sqrt(2.0) * LANDSCAPE_SIDE))

    def _compute_reward(self, action: np.ndarray) -> float:
        """
        Running reward, thesis Eq. (2)-(8):

            R_dist   = d_g(t-1) - d_g(t)
            R_state  = |d_xy,desired - d_xy| + |d_z,desired - d_z|
            R_obs    = 1 - clip[(d - d_crash) / 5, 0, 1]
            R_action = R_velocity + R_yaw_error
            R_t      = K1*R_dist + K2*R_state + K3*R_obs + K4*R_action

        Terminal rewards (+10 reach, -20 crash, -10 outside) are applied in
        _check_done(). The previous distance to the goal is cached each step so
        that R_dist is a genuine progress term rather than an absolute one.
        """
        pos_x, pos_y, pos_z = self.client.get_position()
        goal_x, goal_y, goal_z = self.goal_position

        d_xy = math.sqrt((goal_x - pos_x) ** 2 + (goal_y - pos_y) ** 2)
        d_z = goal_z - pos_z

        previous = getattr(self, "_previous_distance", None)
        self._previous_distance = d_xy
        if previous is None:
            r_distance = 0.0
        else:
            r_distance = previous - d_xy

        # R_state - gap between the desired and the actual state. The desired
        # state is "on the goal", so this reduces to the goal offset itself.
        r_state = abs(d_xy) + abs(d_z)

        # R_obs - clearance from the nearest obstacle, from the depth image.
        clearance = self.last_visibility if self.last_visibility is not None else 0.0
        r_obstacle = 1.0 - float(np.clip((clearance - CRASH_DISTANCE) / OBSTACLE_SCALE,
                                         0.0, 1.0))

        # R_action - penalise velocity error and heading error.
        vel_x, vel_y, vel_z = self.client.get_velocity()
        speed = math.sqrt(vel_x ** 2 + vel_y ** 2)
        commanded = abs(action[0]) * MAX_VELOCITY_HORIZONTAL
        r_velocity = abs(MAX_VELOCITY_HORIZONTAL - speed) / MAX_VELOCITY_HORIZONTAL
        yaw_error = abs(math.degrees(action[2] * math.radians(MAX_YAW_RATE)))
        r_yaw_error = abs(yaw_error / MAX_YAW_ERROR_DEG)
        r_action = r_velocity + r_yaw_error

        return float(
            K1 * r_distance
            + K2 * r_state
            + K3 * r_obstacle
            + K4 * r_action
        )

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
