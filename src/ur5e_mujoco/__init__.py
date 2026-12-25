"""UR5e pick-and-place in MuJoCo with domain randomization."""

from .gl import select_gl_backend

select_gl_backend()

from gymnasium.envs.registration import register  # noqa: E402

from .dr_config import DRConfig, EnvConfig, PerturbationConfig, load_config  # noqa: E402
from .env import UR5ePickPlaceEnv  # noqa: E402

register(id="UR5ePickPlace-v0", entry_point="ur5e_mujoco.env:UR5ePickPlaceEnv")

__all__ = ["DRConfig", "EnvConfig", "PerturbationConfig", "UR5ePickPlaceEnv", "load_config"]
