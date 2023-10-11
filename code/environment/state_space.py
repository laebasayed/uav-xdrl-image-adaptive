"""
STATE SPACE DEFINITION & EXTRACTION
====================================

File: state_space.py
Purpose: Extract 6D state vector from AirSim and normalize for policy network
Reference: Thesis Section 4.1 - State Representation
          Thesis Table 4.1 - State Vector Components
          Thesis Section 5.3 - Normalization Scheme

STATE VECTOR: [x, y, distance_to_goal, v_xy, v_z, omega_z]
- 6 continuous dimensions
- Normalized to [-1, 1] for neural network input
- Extracted from AirSim position, velocity, and goal location
"""

import numpy as np
import math
from typing import Tuple, Dict, List

# ============================================================================
# STATE VECTOR DEFINITION (from thesis)
# ============================================================================

class StateSpace:
    """
    Thesis 6D State Representation
    
    STATE VECTOR s = [x, y, d, v_xy, v_z, ω_z]
    
    Where:
        x      : Horizontal position - East-West (meters)
        y      : Horizontal position - North-South (meters)
        d      : Distance to goal (meters)
        v_xy   : Horizontal velocity magnitude (m/s)
        v_z    : Vertical velocity (m/s)
        ω_z    : Yaw rotation rate (rad/s)
    
    Reference: Thesis Table 4.1
    """
    
    # STATE DIMENSIONS
    STATE_NAMES = ['x', 'y', 'distance_to_goal', 'v_xy', 'v_z', 'omega_z']
    STATE_DIM = len(STATE_NAMES)
    STATE_UNITS = ['meters', 'meters', 'meters', 'm/s', 'm/s', 'rad/s']
    
    # ================================================================
    # NORMALIZATION BOUNDS (Physical Ranges)
    # ================================================================
    
    """
    From Thesis Section 5.3 - Normalization:
    
    "States are normalized to [-1, 1] using physical bounds knowledge.
     This improves neural network training stability and convergence."
    
    Normalization formula:
        s_norm = 2 * (s_phys - s_min) / (s_max - s_min) - 1
    
    Range verification:
        When s_phys = s_min  → s_norm = -1
        When s_phys = s_max  → s_norm = +1
    """
    
    PHYSICAL_BOUNDS = {
        'x': {
            'min': -140.0,              # meters (workspace bound)
            'max': 140.0,               # meters (workspace bound)
            'range': 280.0,
            'description': 'Horizontal X position'
        },
        'y': {
            'min': -140.0,              # meters (workspace bound)
            'max': 140.0,               # meters (workspace bound)
            'range': 280.0,
            'description': 'Horizontal Y position'
        },
        'distance_to_goal': {
            'min': 0.0,                 # meters (at goal)
            'max': 362.0,               # meters (diagonal of 256x256 landscape)
            'range': 362.0,
            'description': 'Euclidean distance to goal'
            # max_distance_calculation: sqrt(280^2 + 280^2) = 395.98 ≈ 362
        },
        'v_xy': {
            'min': 0.0,                 # m/s (stationary)
            'max': 5.0,                 # m/s (max forward velocity)
            'range': 5.0,
            'description': 'Horizontal velocity magnitude'
        },
        'v_z': {
            'min': -2.0,                # m/s (max downward)
            'max': 2.0,                 # m/s (max upward)
            'range': 4.0,
            'description': 'Vertical velocity'
        },
        'omega_z': {
            'min': -math.pi,            # rad/s (-180°/s roughly)
            'max': math.pi,             # rad/s (+180°/s roughly)
            'range': 2 * math.pi,
            'description': 'Yaw rotation rate'
        }
    }
    
    # ================================================================
    # STATE EXTRACTION CLASS
    # ================================================================

class StateExtractor:
    """
    Extract and normalize 6D state from AirSim sensor measurements.
    
    Input: AirSim pose, velocity, goal position
    Output: Normalized 6D state vector ∈ [-1, 1]^6
    
    Reference: Thesis Algorithm 1 - State Extraction
    """
    
    def __init__(self, goal_pos: Tuple[float, float, float]):
        """
        Initialize state extractor with goal position.
        
        Args:
            goal_pos: (goal_x, goal_y, goal_z) in meters
        """
        self.goal_x = goal_pos[0]
        self.goal_y = goal_pos[1]
        self.goal_z = goal_pos[2]
    
    def set_goal(self, goal_x: float, goal_y: float, goal_z: float = 5.0):
        """Update goal position."""
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.goal_z = goal_z
    
    # ================================================================
    # EXTRACT STATE FROM AIRSIM MEASUREMENTS
    # ================================================================
    
    def extract_state_raw(
        self,
        pos_x: float,
        pos_y: float,
        pos_z: float,
        vel_x: float,
        vel_y: float,
        vel_z: float,
        omega_z: float
    ) -> np.ndarray:
        """
        Extract raw 6D state from AirSim measurements.
        
        Args:
            pos_x, pos_y, pos_z: Vehicle position in meters
            vel_x, vel_y, vel_z: Velocity in meters/second
            omega_z: Yaw rate in rad/second
        
        Returns:
            state_raw: 6D array [x, y, distance, v_xy, v_z, omega_z]
        
        Reference: Thesis Equation 4.1
        """
        # Position components
        x = pos_x
        y = pos_y
        
        # Distance to goal (Euclidean)
        distance_to_goal = np.sqrt(
            (pos_x - self.goal_x)**2 +
            (pos_y - self.goal_y)**2
        )
        
        # Horizontal velocity magnitude
        v_xy = np.sqrt(vel_x**2 + vel_y**2)
        
        # Vertical velocity (already scalar)
        v_z = vel_z
        
        # Yaw rate (already scalar)
        omega_z_rate = omega_z
        
        # Assemble state vector
        state_raw = np.array([
            x,
            y,
            distance_to_goal,
            v_xy,
            v_z,
            omega_z_rate
        ], dtype=np.float32)
        
        return state_raw
    
    # ================================================================
    # NORMALIZATION / DENORMALIZATION
    # ================================================================
    
    @staticmethod
    def normalize_state(state_raw: np.ndarray) -> np.ndarray:
        """
        Normalize state to [-1, 1] range.
        
        Formula (Thesis Section 5.3):
            s_norm = 2 * (s_raw - s_min) / (s_max - s_min) - 1
        
        Args:
            state_raw: Raw 6D state vector
        
        Returns:
            state_norm: Normalized state ∈ [-1, 1]^6
        
        Reference: Thesis Equation 4.2
        """
        state_norm = np.zeros_like(state_raw, dtype=np.float32)
        bounds = StateSpace.PHYSICAL_BOUNDS
        names = StateSpace.STATE_NAMES
        
        for i, name in enumerate(names):
            bound = bounds[name]
            s_min = bound['min']
            s_max = bound['max']
            s_range = bound['range']
            
            # Apply normalization formula
            state_norm[i] = 2.0 * (state_raw[i] - s_min) / s_range - 1.0
            
            # Clip to [-1, 1] to handle numerical artifacts
            state_norm[i] = np.clip(state_norm[i], -1.0, 1.0)
        
        return state_norm
    
    @staticmethod
    def denormalize_state(state_norm: np.ndarray) -> np.ndarray:
        """
        Denormalize state from [-1, 1] back to physical units.
        
        Inverse formula:
            s_raw = (s_norm + 1) * (s_max - s_min) / 2 + s_min
        
        Args:
            state_norm: Normalized state ∈ [-1, 1]^6
        
        Returns:
            state_raw: Raw state in physical units
        """
        state_raw = np.zeros_like(state_norm, dtype=np.float32)
        bounds = StateSpace.PHYSICAL_BOUNDS
        names = StateSpace.STATE_NAMES
        
        for i, name in enumerate(names):
            bound = bounds[name]
            s_min = bound['min']
            s_max = bound['max']
            s_range = bound['range']
            
            # Apply inverse normalization
            state_raw[i] = (state_norm[i] + 1.0) * s_range / 2.0 + s_min
        
        return state_raw
    
    # ================================================================
    # COMPLETE STATE EXTRACTION PIPELINE
    # ================================================================
    
    def get_state(
        self,
        pos_x: float,
        pos_y: float,
        pos_z: float,
        vel_x: float,
        vel_y: float,
        vel_z: float,
        omega_z: float,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Complete pipeline: Extract → Normalize → Return.
        
        Args:
            pos_x, pos_y, pos_z: Vehicle position (meters)
            vel_x, vel_y, vel_z: Velocity (m/s)
            omega_z: Yaw rate (rad/s)
            normalize: If True, return normalized state; else raw state
        
        Returns:
            state: 6D array (normalized to [-1, 1] if requested)
        
        Reference: Thesis Algorithm 1
        """
        # Step 1: Extract raw state
        state_raw = self.extract_state_raw(
            pos_x, pos_y, pos_z,
            vel_x, vel_y, vel_z,
            omega_z
        )
        
        # Step 2: Normalize if requested
        if normalize:
            state = self.normalize_state(state_raw)
        else:
            state = state_raw
        
        return state
    
    # ================================================================
    # STATE STATISTICS & ANALYSIS
    # ================================================================
    
    @staticmethod
    def get_state_statistics(
        states: List[np.ndarray] | np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute statistics of state samples (for analysis).
        
        Args:
            states: List of state vectors or stacked array (N, 6)
        
        Returns:
            stats: Dictionary with mean, std, min, max for each dimension
        """
        if isinstance(states, list):
            states = np.array(states)
        
        stats = {}
        names = StateSpace.STATE_NAMES
        
        for i, name in enumerate(names):
            values = states[:, i] if states.ndim > 1 else states[i]
            stats[name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
            }
        
        return stats
    
    @staticmethod
    def print_state_info(state: np.ndarray, normalized: bool = True):
        """Pretty print state vector information."""
        names = StateSpace.STATE_NAMES
        bounds = StateSpace.PHYSICAL_BOUNDS
        
        print(f"\n{'STATE VECTOR (6D)':=^60}")
        print(f"{'Normalized' if normalized else 'Raw'} values:")
        print(f"{'-'*60}")
        
        for i, (name, value) in enumerate(zip(names, state)):
            bound = bounds[name]
            unit = StateSpace.STATE_UNITS[i]
            print(f"  {i+1}. {name:20} = {value:8.4f}  [{unit}]")
        
        print(f"{'-'*60}\n")


# ============================================================================
# EXAMPLE USAGE & VERIFICATION
# ============================================================================

if __name__ == '__main__':
    # Create state extractor with goal at (100, 100, 5)
    extractor = StateExtractor((100.0, 100.0, 5.0))
    
    # Example measurement from AirSim:
    # - Drone at (20, 20, 8) meters
    # - Velocity (1.5, 1.5, 0.1) m/s
    # - Yaw rate 0.5 rad/s
    
    print("="*60)
    print("STATE EXTRACTION EXAMPLE")
    print("="*60)
    
    state_raw = extractor.extract_state_raw(
        pos_x=20.0, pos_y=20.0, pos_z=8.0,
        vel_x=1.5, vel_y=1.5, vel_z=0.1,
        omega_z=0.5
    )
    
    print("\n1. RAW STATE (physical units):")
    extractor.print_state_info(state_raw, normalized=False)
    
    state_norm = extractor.normalize_state(state_raw)
    print("2. NORMALIZED STATE ([-1, 1]):")
    extractor.print_state_info(state_norm, normalized=True)
    
    state_recovered = extractor.denormalize_state(state_norm)
    print("3. RECOVERED STATE (denormalized):")
    extractor.print_state_info(state_recovered, normalized=False)
    
    print("4. VERIFICATION:")
    print(f"   Raw vs Recovered difference: {np.max(np.abs(state_raw - state_recovered)):.6f}")
    print(f"   → Normalization reversible: {np.allclose(state_raw, state_recovered)}")
    
    print("\n5. COMPLETE PIPELINE (one-shot):")
    state_complete = extractor.get_state(
        pos_x=20.0, pos_y=20.0, pos_z=8.0,
        vel_x=1.5, vel_y=1.5, vel_z=0.1,
        omega_z=0.5,
        normalize=True
    )
    print(f"   State shape: {state_complete.shape}")
    print(f"   State range: [{state_complete.min():.4f}, {state_complete.max():.4f}]")
    print(f"   Matches direct normalization: {np.allclose(state_complete, state_norm)}")
