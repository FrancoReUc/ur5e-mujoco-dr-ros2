"""Parts of the ROS 2 package that need no ROS: observation hand-over and packaging."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "ros2_ws" / "src" / "ur5e_mujoco_ros2" / "ur5e_mujoco_ros2"


def test_policy_node_has_no_route_to_the_simulator():
    source = (PACKAGE / "rgbd_policy_node.py").read_text()
    for forbidden in ("UR5ePickPlaceEnv", "ur5e_mujoco.env", "xpos", "qpos", "episode_status", "STATUS_TOPIC"):
        assert forbidden not in source, forbidden


def test_proprio_layout_leaves_out_every_cube_slot():
    """Read without importing protocol.py, which needs rclpy."""
    import ast

    import numpy as np

    from ur5e_mujoco.perception import CUBE_EE, CUBE_POS, CUBE_QUAT, CUBE_VEL, GOAL_CUBE

    tree = ast.parse((PACKAGE / "protocol.py").read_text())
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "PROPRIO")
    layout = eval(compile(ast.Expression(node), "protocol", "eval"), {"slice": slice})
    sent = {i for part in layout.values() for i in range(40)[part]}
    cube = set(np.r_[CUBE_POS, CUBE_QUAT, CUBE_VEL, CUBE_EE, GOAL_CUBE])
    assert not sent & cube
    assert sent | cube == set(range(40))  # the estimate and proprioception cover the observation
