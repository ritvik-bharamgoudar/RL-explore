"""Random indoor environments (rooms connected by doors and/or corridors) for Gymnasium."""

from gymnasium.envs.registration import register

from .env import IndoorEnv
from .map_generator import CONNECTION_MODES, FREE, WALL, generate_indoor_map, is_connected

register(id="IndoorEnv-v0", entry_point="indoor_env.env:IndoorEnv")

__all__ = [
    "IndoorEnv",
    "generate_indoor_map",
    "is_connected",
    "CONNECTION_MODES",
    "UNKNOWN",
    "FREE",
    "WALL",
]
