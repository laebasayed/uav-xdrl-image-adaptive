"""
THESIS CONSTANTS AND PARAMETERS
================================

Values transcribed from the SCES 2024 publication
"Autonomous Navigation of Drones Using Explainable Deep Reinforcement Learning
in Foggy Environment" (IEEE SCES, June 2024).

Every numeric value below comes from a table or equation in that publication:

  Table I     Parameters for the simulation environment
  Table II    Hyperparameters for the DRL algorithms
  Table III   Evaluation metrics for DRL algorithms (TD3 vs PPO)
  Table IV    Evaluation metrics in foggy condition (fog density = 40%)
  Table V     Feature contribution for state-action pairs
  Eq. (2)-(8) Reward mechanism

Where an implementation detail differs from the paper, the difference is called
out in a comment rather than quietly changed.
"""

import math

# ============================================================================
# PROJECT METADATA
# ============================================================================

PROJECT_TITLE = "Autonomous Navigation of Drones Using Explainable DRL in Foggy Environment"
AUTHORS = ["Laeba Jeelani Sayed (BT20MEC059)", "Pawan Kumar Souripalli (BT20MEC103)"]
SUPERVISOR = "Dr. Shital S. Chiddarwar"
INSTITUTION = "Visvesvaraya National Institute of Technology (VNIT), Nagpur"
SUBMISSION_DATE = "May 2024"

# ============================================================================
# STATE SPACE
# Feature names follow the state list used for the explainability study
# (report SCES Table V and the LIME/SHAP feature names), i.e. the six quantities
# the trained agent was actually analysed over.
# ============================================================================

STATE_DIMENSION = 6

STATE_NAMES = [
    "distance_to_goal",          # distance from the UAV to the goal
    "relative_z_pose",           # vertical distance to the goal
    "relative_yaw",              # heading error toward the goal
    "linear_velocity_xy",        # horizontal velocity
    "linear_velocity_z",         # vertical velocity
    "angular_velocity_yawrate",  # yaw rate
]

STATE_UNITS = ["m", "m", "rad", "m/s", "m/s", "rad/s"]

STATE_DIM = STATE_DIMENSION

# ============================================================================
# ACTION SPACE
# Action names follow report SCES Table V.
# ============================================================================

ACTION_DIMENSION = 3

ACTION_NAMES = ["velocity_xy", "velocity_z", "yaw_rate"]

ACTION_DIM = ACTION_DIMENSION

# ============================================================================
# SIMULATION ENVIRONMENT  (report SCES Table I)
# ============================================================================

SIMULATION_PARAMETERS = {
    "time_step": 0.1,                    # s
    "max_acceleration_horizontal": 2.0,  # m/s^2
    "max_velocity_horizontal": 5.0,      # m/s
    "min_velocity_horizontal": 0.5,      # m/s
    "max_velocity_vertical": 2.0,        # m/s
    "max_yaw_rate": 50.0,                # deg/s
    "crash_distance": 2.0,               # m
    "accept_radius": 2.0,                # m
}

ENVIRONMENT_NAME = "Landscape Mountains (customised)"
LANDSCAPE_SIDE = 256          # m, square environment
GOAL_DISTANCE = 90.0          # m, approximate distance to the goal
EPISODE_MAX_STEPS = 300

# ============================================================================
# DRL HYPERPARAMETERS  (report SCES Table II)
# ============================================================================

DRL_HYPERPARAMETERS = {
    "gamma": 0.99,
    "learning_rate": 1e-3,
    "learning_starts": 1000,
    "buffer_size": 50000,
    "batch_size": 128,
    "train_frequency": 100,
    "gradient_steps": 200,
    "action_noise_sigma": 0.1,
}

# ============================================================================
# REWARD MECHANISM  (report section 3.A, Eq. 2-8)
# ============================================================================

REWARD = {
    # terminal rewards
    "reach": 10.0,
    "crash": -20.0,
    "outside": -10.0,
    "running": 0.0,

    # weights of the four running components, Eq. (8)
    "k1_distance": 1.0,
    "k2_state": 1.0,
    "k3_obstacle": 1.0,
    "k4_action": 1.0,

    # constants used inside the components
    "max_velocity": 5.0,     # Eq. (6)
    "max_yaw_error": 90.0,   # Eq. (7), degrees
    "obstacle_scale": 5.0,   # Eq. (4), denominator
}

# ============================================================================
# RESULTS
# ============================================================================
# The measured outcomes of this project are reported in the SCES 2024 paper
# (IEEE), so the result tables are not duplicated here. See the citation in
# README.md. What remains in this file is configuration, which the code needs
# to run.
#
# The one result-related item kept is the state/action correlation list, because
# it names the six state features and three actions the implementation uses.

STATE_ACTION_CORRELATION = {
    "velocity_xy": ["angular_velocity_yawrate", "linear_velocity_xy"],
    "velocity_z": ["relative_z_pose", "relative_yaw", "linear_velocity_z"],
    "yaw_rate": ["linear_velocity_z", "relative_z_pose", "angular_velocity_yawrate"],
}

# ============================================================================
# IMAGE-ADAPTIVE MODULE  (report section 5.3-5.4)
# ============================================================================

# CNN-PP: five convolutional blocks (3x3, stride 2, leaky ReLU) + two FC layers
CNN_PP_CONFIG = {
    "input_size": 256,
    "num_conv_blocks": 5,
    "kernel_size": 3,
    "stride": 2,
    "num_fc_layers": 2,
}

# The six DIP filters, in the order listed in the report
DIP_FILTERS = ["defog", "white_balance", "gamma", "contrast", "tone", "sharpen"]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def normalize(value, low, high):
    """Map a physical value into [-1, 1]."""
    return 2.0 * (value - low) / (high - low) - 1.0


def denormalize(value, low, high):
    """Inverse of normalize()."""
    return (value + 1.0) / 2.0 * (high - low) + low


def scale_action(action, max_velocity, max_vertical, max_yaw_rate_deg):
    """Scale a normalised [-1, 1] action to physical units."""
    return (
        action[0] * max_velocity,
        action[1] * max_vertical,
        math.radians(action[2] * max_yaw_rate_deg),
    )


if __name__ == "__main__":
    print(PROJECT_TITLE)
    print("Authors   :", ", ".join(AUTHORS))
    print("Supervisor:", SUPERVISOR)
    print("Year      :", SUBMISSION_DATE)
    print()
    print("State dimension :", STATE_DIMENSION, STATE_NAMES)
    print("Action dimension:", ACTION_DIMENSION, ACTION_NAMES)
    print()
    print("Measured results: see the SCES 2024 paper (cited in README.md).")
