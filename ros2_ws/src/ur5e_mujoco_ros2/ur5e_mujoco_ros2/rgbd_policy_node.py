"""RGB-D perception and ONNX policy node.

Inputs are the camera images, CameraInfo, the camera transform and
proprioception; it has no simulator and never receives the cube pose. The
estimator and the observation assembly are those of ``ur5e_mujoco.perception``.
"""

import json

from . import bootstrap

REPO = bootstrap.setup()

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, String  # noqa: E402
from tf2_ros import Buffer, TransformException, TransformListener  # noqa: E402

from ur5e_mujoco.onnx_policy import OnnxPolicy  # noqa: E402
from ur5e_mujoco.perception import Camera, CubeTracker, observe_with_estimate  # noqa: E402

from . import protocol  # noqa: E402

PARTS = ("rgb", "depth", "info", "proprio")


def camera_model(info: CameraInfo, transform) -> Camera:
    """Pinhole model of ``perception.py`` from CameraInfo and the optical-frame pose."""
    t, r = transform.transform.translation, transform.transform.rotation
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.array([r.w, r.x, r.y, r.z]))
    return Camera(info.k[0], info.k[4], info.k[2] + 0.5, info.k[5] + 0.5,
                  matrix.reshape(3, 3) @ protocol.GL_TO_OPTICAL, np.array([t.x, t.y, t.z]))


class RGBDPolicyNode(Node):
    def __init__(self):
        super().__init__("rgbd_policy_node")
        onnx_path = self.declare_parameter("onnx", "outputs/onnx/dr_v4_s0_latest.onnx").value
        path = REPO / onnx_path
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/export_onnx.py")
        self.policy = OnnxPolicy(path)
        self.tracker = CubeTracker()
        self.grip_cmd = -1.0
        self.last_key = None
        self.last_action = None
        self.frames: dict[tuple[int, int], dict] = {}
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.action_pub = self.create_publisher(Float32MultiArray, protocol.ACTION_TOPIC, protocol.QOS)
        for part, kind, topic in (("rgb", Image, protocol.RGB_TOPIC), ("depth", Image, protocol.DEPTH_TOPIC),
                                  ("info", CameraInfo, protocol.INFO_TOPIC)):
            self.create_subscription(kind, topic, lambda msg, part=part: self.collect(
                (msg.header.stamp.sec, msg.header.stamp.nanosec), part, msg), protocol.QOS)
        self.create_subscription(String, protocol.PROPRIO_TOPIC, self.on_proprio, protocol.QOS)
        self.get_logger().info(f"policy {path.name} on CPU")

    def on_proprio(self, msg: String) -> None:
        proprio = json.loads(msg.data)
        self.collect(tuple(proprio["stamp"]), "proprio", proprio)

    def collect(self, stamp: tuple[int, int], part: str, value) -> None:
        """Gather the four messages of one step (matched by stamp), then act."""
        frame = self.frames.setdefault(stamp, {})
        frame[part] = value
        if all(name in frame for name in PARTS):
            self.act(frame)
            self.frames = {k: v for k, v in self.frames.items() if k > stamp}
        while len(self.frames) > 4:
            del self.frames[min(self.frames)]

    def act(self, frame: dict) -> None:
        proprio, info = frame["proprio"], frame["info"]
        key = f"{proprio['episode']}:{proprio['step']}"
        if key == self.last_key:  # retransmitted observation: do not filter it twice
            self.action_pub.publish(self.last_action)
            return
        try:
            transform = self.tf_buffer.lookup_transform(protocol.WORLD_FRAME, info.header.frame_id, Time())
        except TransformException as error:
            self.get_logger().warning(f"camera pose not available yet: {error}")
            return  # the sim node retransmits
        if proprio["step"] == 0:
            self.tracker.reset()
            self.grip_cmd = -1.0
        shape = (info.height, info.width)
        rgb = np.frombuffer(frame["rgb"].data, np.uint8).reshape(*shape, 3)
        depth = np.frombuffer(frame["depth"].data, np.float32).reshape(shape)
        obs = observe_with_estimate(self.tracker, protocol.unpack_proprio(proprio), rgb, depth,
                                    camera_model(info, transform), self.grip_cmd)
        action = self.policy(obs)
        self.grip_cmd = float(np.clip(action[4], -1.0, 1.0))
        message = Float32MultiArray(data=[float(v) for v in action])
        message.layout.dim = [MultiArrayDimension(label=key, size=5, stride=5)]
        self.action_pub.publish(message)
        self.last_key, self.last_action = key, message


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RGBDPolicyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
