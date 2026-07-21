"""Project Akaiwa (赤岩) — Mars-colonization MARL competition environment."""

from .env import AkaiwaEnv
from .params import EnvParams, sample_params, revealed_dict
from .replay import RecordEpisode

__version__ = "0.1.0"
__all__ = ["AkaiwaEnv", "EnvParams", "sample_params", "revealed_dict",
           "RecordEpisode"]
