"""
Autonomous navigation of drones using explainable deep reinforcement learning.

Implementation of the system described in the SCES 2024 publication
"Autonomous Navigation of Drones Using Explainable Deep Reinforcement Learning
in Foggy Environment".

Sub-packages:
    environment  AirSim client, Gym-style environment and state extraction
    perception   Image-adaptive defogging (CNN-PP + six DIP filters)
    algorithms   TD3 and PPO
    scripts      Training, evaluation and explainability entry points
"""

from .thesis_constants import (
    STATE_DIMENSION,
    ACTION_DIMENSION,
    STATE_NAMES,
    ACTION_NAMES,
)

__version__ = "1.0.0"
__license__ = "MIT"

__all__ = [
    "STATE_DIMENSION",
    "ACTION_DIMENSION",
    "STATE_NAMES",
    "ACTION_NAMES",
]
