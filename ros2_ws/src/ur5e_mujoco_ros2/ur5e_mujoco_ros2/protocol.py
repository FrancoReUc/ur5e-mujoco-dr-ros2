"""Topics and message layouts shared by the two nodes.

``/ur5e/proprio`` (std_msgs/String, JSON): ``episode``, ``seed``, ``step``,
``stamp`` = [sec, nanosec] of the images that belong to this step, and the
proprioceptive slices of the state observation listed in ``PROPRIO``. It holds
no cube information. ``step`` 0 starts an episode (the policy resets its tracker).

``/ur5e/action`` (std_msgs/Float32MultiArray): ``data`` = [dx, dy, dz, dyaw,
gripper] in [-1, 1]; ``layout.dim[0].label`` = "<episode>:<step>" of the
observation it answers.

Camera: CameraInfo ``k`` uses the ROS pixel-centre convention; the pose is the
static transform ``world`` -> ``front_rgbd_optical_frame`` (x right, y down,
z forward).
"""

import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

RGB_TOPIC = "/front_rgbd/image_raw"
DEPTH_TOPIC = "/front_rgbd/depth/image_raw"
INFO_TOPIC = "/front_rgbd/camera_info"
PROPRIO_TOPIC = "/ur5e/proprio"
ACTION_TOPIC = "/ur5e/action"
JOINT_TOPIC = "/joint_states"
STATUS_TOPIC = "/ur5e/episode_status"
WORLD_FRAME = "world"
CAMERA_FRAME = "front_rgbd_optical_frame"
QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
# OpenGL camera axes (+Y up, -Z forward) <-> ROS optical axes (+Y down, +Z forward)
GL_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])

STATE_DIM = 40
PROPRIO = {
    "q": slice(0, 6),
    "qd": slice(6, 12),
    "ee": slice(12, 15),
    "ee_yaw_sin_cos": slice(15, 17),
    "gripper_opening": slice(17, 18),
    "target_minus_ee": slice(18, 21),
    "goal": slice(31, 34),
}


def pack_proprio(obs: np.ndarray) -> dict:
    return {name: [float(v) for v in obs[part]] for name, part in PROPRIO.items()}


def unpack_proprio(message: dict) -> np.ndarray:
    """State vector with the proprioceptive slots filled and every cube slot zero."""
    obs = np.zeros(STATE_DIM, np.float32)
    for name, part in PROPRIO.items():
        obs[part] = message[name]
    return obs
