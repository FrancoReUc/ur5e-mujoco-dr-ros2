"""Environment, domain-randomization and perturbation settings (loadable from YAML)."""

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

Range = tuple[float, float]


@dataclass
class DRConfig:
    """Per-episode randomization. All of it is inactive when ``enabled`` is False."""

    enabled: bool = False
    # Multipliers on the nominal values
    surface_friction_scale: Range = (0.6, 1.4)  # cube and table
    pad_friction_scale: Range = (0.7, 1.3)  # gripper pads
    cube_mass_scale: Range = (0.5, 2.0)
    # Gaussian noise standard deviations on state observations
    joint_pos_noise: float = 0.005  # rad
    joint_vel_noise: float = 0.02  # rad/s
    position_noise: float = 0.005  # m (end effector, cube, goal)
    # Camera sensor noise
    rgb_noise: float = 4.0  # intensity levels out of 255
    depth_noise: float = 0.003  # m
    depth_dropout: float = 0.005  # fraction of pixels returning 0


@dataclass
class PoseConfig:
    """Initial cube and goal poses (world x/y in metres), independent of DR."""

    randomize: bool = True  # False: use nominal_cube_pos / nominal_goal_pos, zero yaw
    cube_x: Range = (0.38, 0.55)
    cube_y: Range = (-0.22, -0.02)
    cube_yaw: Range = (-0.7854, 0.7854)
    goal_x: Range = (0.38, 0.55)
    goal_y: Range = (0.06, 0.24)


@dataclass
class PerturbationConfig:
    """One random external-force pulse per episode on the cube and on the arm."""

    enabled: bool = False
    start_step: tuple[int, int] = (10, 100)
    duration_steps: tuple[int, int] = (2, 8)
    cube_force: Range = (0.3, 1.5)  # N
    arm_force: Range = (10.0, 40.0)  # N
    arm_body: str = "robot_forearm_link"


@dataclass
class EnvConfig:
    max_episode_steps: int = 200
    frame_skip: int = 25  # 25 x 2 ms = 20 Hz control
    use_rgb: bool = False
    use_depth: bool = False
    camera: str = "overhead"
    image_height: int = 128
    image_width: int = 128
    nominal_cube_pos: tuple[float, float] = (0.46, -0.12)
    nominal_goal_pos: tuple[float, float] = (0.46, 0.15)
    poses: PoseConfig = field(default_factory=PoseConfig)
    dr: DRConfig = field(default_factory=DRConfig)
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)


def _build(cls, data: dict):
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})


def load_config(path: str | Path) -> EnvConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}
    poses = _build(PoseConfig, data.pop("poses", {}))
    dr = _build(DRConfig, data.pop("dr", {}))
    perturbation = _build(PerturbationConfig, data.pop("perturbation", {}))
    return _build(EnvConfig, {**data, "poses": poses, "dr": dr, "perturbation": perturbation})
