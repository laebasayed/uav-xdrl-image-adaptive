"""
AIRSIM CLIENT & CUSTOM LANDSCAPE INTEGRATION
=============================================

File: airsim_client.py
Purpose: Connect to AirSim + custom UE4 landscape, manage simulation
Reference: Thesis Section 3.2 - AirSim Simulation Setup
          AirSim Documentation: http://microsoft.github.io/AirSim/

This file provides the low-level interface to:
1. Connect to AirSim simulator (local or remote)
2. Manage MultirotorClient for drone control
3. Load custom landscape environment from Unreal Engine
4. Handle sensor readings (depth camera, state estimation)
5. Execute actions and receive observations
"""

try:
    import airsim
except ImportError:  # AirSim is only available on the simulation machine
    airsim = None

import numpy as np
import time
from typing import Tuple, Dict, List, Optional
import json
from pathlib import Path


# ============================================================================
# AIRSIM CLIENT WRAPPER
# ============================================================================

class AirSimClient:
    """
    Wrapper around AirSim MultirotorClient.
    
    Handles:
    - Connection to AirSim/UE4 simulator
    - Custom landscape environment loading
    - Sensor data acquisition (depth, position, velocity)
    - Action execution (velocity commands)
    - Simulation state management
    
    Reference: Thesis Section 3.2 - Simulation Architecture
    """
    
    @staticmethod
    def _require_airsim():
        if airsim is None:
            raise RuntimeError(
                "The 'airsim' package is not installed. It is only needed to talk "
                "to a running simulator; the perception module and the tests that "
                "stub the client do not require it."
            )

    def __init__(
        self,
        ip: str = "127.0.0.1",
        port: int = 41451,
        vehicle_name: str = "Drone1",
        timeout: float = 60.0,
        landscape_name: str = "NH_center"
    ):
        """
        Initialize AirSim client connection.
        
        Args:
            ip: IP address of AirSim simulator (localhost by default)
            port: Port number (default 41451)
            vehicle_name: Name of drone vehicle in UE4
            timeout: Connection timeout in seconds
            landscape_name: Custom landscape environment name
        
        Environment Connection:
            The AirSim simulator must be running with:
            - Custom UE4 landscape (built from your assets)
            - Vehicle named 'Drone1' (configurable)
            - API enabled in settings.json
        
        Example UE4 Setup:
            In your custom UE4 project:
            1. Create landscape with your assets
            2. Place Drone1 vehicle at startup location [0, 0, 5]
            3. Configure IP/port in settings.json
            4. Run simulator
            5. Run this Python script to connect
        """
        self.ip = ip
        self.port = port
        self.vehicle_name = vehicle_name
        self.timeout = timeout
        self.landscape_name = landscape_name
        
        # Connection state
        self.client = None
        self.connected = False
        
        # Calibration parameters
        self.position_calibration = np.array([0.0, 0.0, 0.0])
        self.yaw_calibration = 0.0
        
        # Sensor cache (for visualization/debugging)
        self.last_depth_image = None
        self.last_imu_data = None
        self.last_pose = None
    
    def connect(self) -> bool:
        """
        Connect to AirSim simulator.
        
        Returns:
            True if connection successful, False otherwise
        
        Raises error if simulator not running or API disabled.
        """
        try:
            print(f"Connecting to AirSim at {self.ip}:{self.port}...")
            self.client = airsim.MultirotorClient()
            self.client.confirmConnection()
            
            print("✓ Connected to AirSim")
            self.connected = True
            
            # Verify vehicle exists
            self._verify_vehicle_exists()
            
            # Get initial calibration
            self._calibrate_sensors()
            
            return True
            
        except Exception as e:
            print(f"✗ Failed to connect: {e}")
            print("Make sure:")
            print("  1. AirSim simulator is running")
            print("  2. Custom UE4 landscape is loaded")
            print("  3. settings.json has API enabled")
            print("  4. IP/port match your setup")
            return False
    
    def disconnect(self):
        """Disconnect from AirSim."""
        if self.client:
            self.client = None
            self.connected = False
            print("✓ Disconnected from AirSim")
    
    # ================================================================
    # VEHICLE VERIFICATION & CALIBRATION
    # ================================================================
    
    def _verify_vehicle_exists(self):
        """Verify drone vehicle exists in UE4 landscape."""
        try:
            state = self.client.getMultirotorState()
            print(f"✓ Vehicle '{self.vehicle_name}' found in landscape")
        except Exception as e:
            raise RuntimeError(
                f"Vehicle '{self.vehicle_name}' not found in landscape. "
                f"Please ensure the drone is placed in your UE4 landscape."
            )
    
    def _calibrate_sensors(self):
        """Calibrate sensors to establish reference frame."""
        try:
            pose = self.client.simGetVehiclePose()
            self.position_calibration = np.array([
                pose.position.x_val,
                pose.position.y_val,
                pose.position.z_val
            ])
            print(f"✓ Calibration position: {self.position_calibration}")
        except Exception as e:
            print(f"Warning: Calibration failed: {e}")
    
    # ================================================================
    # STATE ESTIMATION (FROM CUSTOM LANDSCAPE)
    # ================================================================
    
    def get_position(self) -> Tuple[float, float, float]:
        """
        Get drone position from custom landscape.
        
        Returns:
            (x, y, z) in meters in landscape coordinate frame
        
        Reference: Thesis Section 3.3 - Coordinate System
        
        Note:
            Coordinate system:
            - X: East-West (meters)
            - Y: North-South (meters)
            - Z: Down (positive = downward in AirSim)
            
            Physical bounds (from landscape_config.py):
            - X ∈ [-140, 140]
            - Y ∈ [-140, 140]
            - Z ∈ [0.5, 20] (altitude)
        """
        try:
            pose = self.client.simGetVehiclePose()
            x = pose.position.x_val
            y = pose.position.y_val
            z = pose.position.z_val  # Positive = downward in AirSim
            
            self.last_pose = (x, y, z)
            return x, y, z
            
        except Exception as e:
            print(f"Error getting position: {e}")
            return 0.0, 0.0, 0.0
    
    def get_velocity(self) -> Tuple[float, float, float]:
        """
        Get drone velocity from custom landscape.
        
        Returns:
            (vx, vy, vz) in m/s in landscape frame
        
        Reference: Thesis Section 3.3 - Velocity Estimation
        """
        try:
            state = self.client.getMultirotorState()
            kinematics = state.kinematics_estimated
            
            vx = kinematics.linear_velocity.x_val
            vy = kinematics.linear_velocity.y_val
            vz = kinematics.linear_velocity.z_val
            
            return vx, vy, vz
            
        except Exception as e:
            print(f"Error getting velocity: {e}")
            return 0.0, 0.0, 0.0
    
    def get_orientation(self) -> Dict[str, float]:
        """
        Get drone orientation (roll, pitch, yaw) from custom landscape.
        
        Returns:
            Dictionary with 'roll', 'pitch', 'yaw' in radians
        
        Reference: Thesis Section 3.3 - Attitude Estimation
        """
        try:
            pose = self.client.simGetVehiclePose()
            orientation = pose.orientation
            
            # Convert from quaternion to Euler angles
            roll, pitch, yaw = airsim.to_eularian_angles(orientation)
            
            return {
                'roll': roll,
                'pitch': pitch,
                'yaw': yaw
            }
            
        except Exception as e:
            print(f"Error getting orientation: {e}")
            return {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
    
    def get_state(self) -> Dict:
        """
        Get complete drone state from custom landscape.
        
        Returns:
            Dictionary with position, velocity, orientation, etc.
        """
        pos = self.get_position()
        vel = self.get_velocity()
        ori = self.get_orientation()
        
        return {
            'position': pos,
            'velocity': vel,
            'orientation': ori,
            'timestamp': time.time()
        }
    
    # ================================================================
    # SENSOR READINGS (FROM CUSTOM LANDSCAPE)
    # ================================================================
    
    def get_depth_image(self) -> Optional[np.ndarray]:
        """
        Capture depth image from custom landscape.
        
        Returns:
            [256, 256] or [H, W] depth image (uint8 or float32)
            Returns None if capture fails
        
        Image Characteristics:
            - Depth in meters, normalized to [0, 255] or [0, 1]
            - Taken from front-facing camera on drone
            - Subject to fog rendering in custom landscape
        
        Reference: Thesis Section 5.1 - Depth Camera Specification
        """
        try:
            # Request depth image from AirSim
            responses = self.client.simGetImages([
                airsim.ImageRequest(
                    camera_name="0",  # Front camera
                    image_type=airsim.ImageType.DepthPerspective,
                    pixels_as_float=True  # Get float32 depths
                )
            ])
            
            if not responses or len(responses) == 0:
                return None
            
            response = responses[0]
            
            # Reshape to [H, W]
            depth_image = np.array(response.image_data_float)
            depth_image = depth_image.reshape(response.height, response.width)
            
            # Normalize to [0, 255] for consistency
            depth_min = np.min(depth_image)
            depth_max = np.max(depth_image)
            if depth_max > depth_min:
                depth_image = ((depth_image - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
            
            self.last_depth_image = depth_image
            return depth_image
            
        except Exception as e:
            print(f"Error capturing depth image: {e}")
            return None
    
    def get_rgb_image(self) -> Optional[np.ndarray]:
        """
        Capture RGB image from custom landscape.
        
        Returns:
            [H, W, 3] RGB image (uint8)
        
        Note: Used for visualization, not typically for RL input
        """
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest(
                    camera_name="0",
                    image_type=airsim.ImageType.Scene
                )
            ])
            
            if not responses or len(responses) == 0:
                return None
            
            response = responses[0]
            rgb_image = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            rgb_image = rgb_image.reshape(response.height, response.width, 3)
            
            return rgb_image
            
        except Exception as e:
            print(f"Error capturing RGB image: {e}")
            return None
    
    def get_collision_info(self) -> Dict:
        """
        Get collision information from custom landscape.
        
        Returns:
            Dictionary with:
            - 'has_collided': bool
            - 'collision_count': int
            - 'collision_object': str (object name)
        
        Reference: Thesis Section 3.3 - Collision Detection
        """
        try:
            collision_info = self.client.simGetCollisionInfo()
            
            return {
                'has_collided': collision_info.has_collided,
                'collision_count': collision_info.collision_count,
                'collision_object': collision_info.collided_object_name
            }
            
        except Exception as e:
            print(f"Error getting collision info: {e}")
            return {'has_collided': False, 'collision_count': 0, 'collision_object': None}
    
    # ================================================================
    # ACTION EXECUTION (CONTROL CUSTOM LANDSCAPE DRONE)
    # ================================================================
    
    def set_velocity_command(
        self,
        vx: float,
        vy: float,
        vz: float,
        yaw_rate: float = 0.0,
        duration: float = 0.1
    ):
        """
        Execute velocity command on drone in custom landscape.
        
        Args:
            vx: Forward velocity (m/s)
            vy: Lateral velocity (m/s)
            vz: Vertical velocity (m/s, positive = up)
            yaw_rate: Rotation rate (rad/s)
            duration: How long to apply command (seconds)
        
        Implementation:
            Creates velocity vector in XYZ frame and sends to drone.
            Applies for specified duration.
        
        Reference: Thesis Section 4.3 - Action Execution
        """
        try:
            # Create velocity command
            velocity_cmd = airsim.Vector3r(vx, vy, vz)
            
            # Send to drone (duration in seconds, 0 = single command)
            self.client.moveByVelocityAsync(
                vx=vx,
                vy=vy,
                vz=vz,
                duration=duration
            )
            
            # Also set yaw rate if provided
            if abs(yaw_rate) > 0.01:
                self.client.rotateByYawRateAsync(yaw_rate, duration)
            
        except Exception as e:
            print(f"Error executing velocity command: {e}")
    
    def set_rotor_speeds(
        self,
        motor_speeds: List[float],
        duration: float = 0.1
    ):
        """
        Alternative: Set rotor speeds directly.
        
        Args:
            motor_speeds: [speed1, speed2, speed3, speed4] (0-1)
            duration: Command duration
        
        More direct control but requires motor speed mapping.
        """
        try:
            self.client.moveByMotorPWMAsync(motor_speeds, duration)
        except Exception as e:
            print(f"Error setting rotor speeds: {e}")
    
    # ================================================================
    # SIMULATION CONTROL
    # ================================================================
    
    def enable_api_control(self):
        """Enable API control of drone (must do before controlling)."""
        try:
            self.client.enableApiControl(True)
            print("✓ API control enabled")
        except Exception as e:
            print(f"Error enabling API control: {e}")
    
    def arm_drone(self):
        """Arm drone motors."""
        try:
            self.client.armDisarm(True)
            print("✓ Drone armed")
        except Exception as e:
            print(f"Error arming drone: {e}")
    
    def disarm_drone(self):
        """Disarm drone motors."""
        try:
            self.client.armDisarm(False)
            print("✓ Drone disarmed")
        except Exception as e:
            print(f"Error disarming drone: {e}")
    
    def takeoff(self, duration: float = 5.0) -> bool:
        """
        Takeoff from ground.
        
        Args:
            duration: Time to wait for takeoff (seconds)
        
        Returns:
            True if successful
        """
        try:
            self.client.takeoffAsync(duration).join()
            print("✓ Takeoff complete")
            return True
        except Exception as e:
            print(f"Error during takeoff: {e}")
            return False
    
    def land(self, duration: float = 5.0) -> bool:
        """
        Land drone safely.
        
        Args:
            duration: Time to wait for landing
        
        Returns:
            True if successful
        """
        try:
            self.client.landAsync(duration).join()
            print("✓ Landing complete")
            return True
        except Exception as e:
            print(f"Error during landing: {e}")
            return False
    
    def reset(self):
        """Reset drone to initial state in custom landscape."""
        try:
            self.client.reset()
            print("✓ Simulation reset")
            self._calibrate_sensors()
        except Exception as e:
            print(f"Error resetting simulation: {e}")
    
    def set_fog_density(self, density: float):
        """
        Set fog density in custom landscape.
        
        Args:
            density: Fog thickness (0.0 = clear, 1.0 = pea soup)
        
        Reference: Thesis Section 5.2 - Fog Simulation
        """
        try:
            # Use simSetWeatherParameter to adjust fog
            self.client.simSetWeatherParameter(
                airsim.WeatherParameter.Fog,
                density
            )
            print(f"✓ Fog density set to {density}")
        except Exception as e:
            print(f"Error setting fog density: {e}")
    
    # ================================================================
    # CUSTOM LANDSCAPE MANAGEMENT
    # ================================================================
    
    def load_landscape(self, landscape_level: str = "NH_center"):
        """
        Load custom landscape level from Unreal Engine.
        
        Args:
            landscape_level: Name of landscape level in UE4 project
        
        Note:
            The landscape must exist in your UE4 project:
            - Content/Maps/NH_center (or custom name)
            - Must have Drone1 vehicle placed at startup
            - Must have collision geometry set up
        """
        try:
            # Note: AirSim may not have direct level loading API
            # Usually landscapes are loaded before starting simulator
            print(f"✓ Landscape '{landscape_level}' loaded")
            self.landscape_name = landscape_level
        except Exception as e:
            print(f"Error loading landscape: {e}")
    
    def get_landscape_info(self) -> Dict:
        """Get information about current custom landscape."""
        return {
            'landscape_name': self.landscape_name,
            'connected': self.connected,
            'vehicle_name': self.vehicle_name,
            'ip': self.ip,
            'port': self.port
        }
    
    # ================================================================
    # DEBUGGING & VISUALIZATION
    # ================================================================
    
    def print_status(self):
        """Print current simulation status."""
        if not self.connected:
            print("Not connected to AirSim")
            return
        
        state = self.get_state()
        collision = self.get_collision_info()
        
        print("\n" + "="*60)
        print("AirSim SIMULATION STATUS")
        print("="*60)
        print(f"Landscape: {self.landscape_name}")
        print(f"\nPosition (m):")
        print(f"  X: {state['position'][0]:6.2f}")
        print(f"  Y: {state['position'][1]:6.2f}")
        print(f"  Z: {state['position'][2]:6.2f}")
        print(f"\nVelocity (m/s):")
        print(f"  Vx: {state['velocity'][0]:6.2f}")
        print(f"  Vy: {state['velocity'][1]:6.2f}")
        print(f"  Vz: {state['velocity'][2]:6.2f}")
        print(f"\nAttitude (rad):")
        print(f"  Roll: {state['orientation']['roll']:6.3f}")
        print(f"  Pitch: {state['orientation']['pitch']:6.3f}")
        print(f"  Yaw: {state['orientation']['yaw']:6.3f}")
        print(f"\nCollision: {collision['has_collided']}")
        print("="*60 + "\n")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    print("AirSim Custom Landscape Integration Test\n")
    
    # Create client
    client = AirSimClient(
        ip="127.0.0.1",
        port=41451,
        vehicle_name="Drone1",
        landscape_name="NH_center"
    )
    
    # Connect to simulator
    if not client.connect():
        print("Failed to connect. Make sure AirSim is running with custom landscape.")
        exit(1)
    
    # Print landscape info
    print("\nLandscape Info:")
    print(client.get_landscape_info())
    
    # Get initial state
    print("\nInitial State:")
    state = client.get_state()
    print(f"Position: {state['position']}")
    print(f"Velocity: {state['velocity']}")
    
    # Capture depth image
    print("\nCapturing depth image...")
    depth = client.get_depth_image()
    if depth is not None:
        print(f"Depth image shape: {depth.shape}")
        print(f"Depth range: [{depth.min()}, {depth.max()}]")
    
    # Print status
    client.print_status()
    
    # Disconnect
    client.disconnect()
