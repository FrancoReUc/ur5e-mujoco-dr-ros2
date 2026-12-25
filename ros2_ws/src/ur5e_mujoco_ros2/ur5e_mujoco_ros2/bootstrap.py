"""Make the simulator and inference libraries importable from the system (ROS) Python.

ROS 2 Jazzy nodes run on /usr/bin/python3, which has rclpy but neither mujoco
nor onnxruntime. Both Pythons are 3.12, so the conda env's site-packages are
*appended* to ``sys.path``: system and ROS packages (numpy included) still win,
and nothing is installed anywhere.

It also selects the Fast DDS profile ``config/fastdds_shm.xml`` (large shared
memory segment for the images) unless a profile is already set.

Overrides: ``UR5E_REPO`` (repository root), ``UR5E_SITE_PACKAGES``,
``FASTRTPS_DEFAULT_PROFILES_FILE``.
"""

import os
import site
import sys
from pathlib import Path


def find_repo() -> Path:
    if "UR5E_REPO" in os.environ:
        return Path(os.environ["UR5E_REPO"]).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "ur5e_mujoco" / "env.py").exists():
            return parent
    raise RuntimeError("repository root not found; set UR5E_REPO")


def setup() -> Path:
    """Extend ``sys.path`` and return the repository root."""
    repo = find_repo()
    packages = Path(os.environ.get(
        "UR5E_SITE_PACKAGES", Path.home() / "miniforge3/envs/ur5e_mujoco/lib/python3.12/site-packages"))
    if not packages.is_dir():
        raise RuntimeError(f"{packages} does not exist; set UR5E_SITE_PACKAGES")
    user = site.getusersitepackages()
    sys.path[:] = [p for p in sys.path if p != user]
    sys.path.extend(p for p in (str(repo / "src"), str(packages)) if p not in sys.path)
    os.environ.setdefault("MUJOCO_GL", "egl")
    # Read by rclpy.init, which runs after this
    os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE",
                          str(repo / "ros2_ws/src/ur5e_mujoco_ros2/config/fastdds_shm.xml"))
    return repo
