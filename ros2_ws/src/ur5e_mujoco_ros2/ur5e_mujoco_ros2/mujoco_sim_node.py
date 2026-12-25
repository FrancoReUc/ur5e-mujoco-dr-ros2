"""MuJoCo simulation node: UR5ePickPlaceEnv plus its RGB-D camera, in lock step.

The simulation advances one control step only when the action answering the
current observation arrives, so a seeded run does not depend on message timing.
Ground truth is used only for ``/ur5e/episode_status`` and the results file.
"""

import json
import time
from pathlib import Path

from . import bootstrap

REPO = bootstrap.setup()

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from array import array  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState  # noqa: E402
from std_msgs.msg import Float32MultiArray, String  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402

from ur5e_mujoco.env import ARM_JOINTS, UR5ePickPlaceEnv  # noqa: E402
from ur5e_mujoco.perception import IMAGE_HEIGHT, IMAGE_WIDTH, capture_rgbd, noise_rng  # noqa: E402

from . import protocol  # noqa: E402

RETRANSMIT_S = 3.0  # republish an unanswered observation
TIMEOUT_S = 90.0  # give up without any progress
SETTLE_S = 2.0  # after matching the peers: samples sent mid-discovery wait for a DDS heartbeat (~3 s)


class MujocoSimNode(Node):
    def __init__(self):
        super().__init__("mujoco_sim_node")
        config = self.declare_parameter("config", "configs/baseline.yaml").value
        self.seed = self.declare_parameter("seed", 20_000).value
        self.episodes = self.declare_parameter("episodes", 5).value
        self.results_path = self.declare_parameter("results_path", "").value
        if self.episodes < 1:
            raise ValueError("episodes must be at least 1")
        self.config = str(REPO / config)
        self.env = UR5ePickPlaceEnv(self.config)

        self.rgb_pub = self.create_publisher(Image, protocol.RGB_TOPIC, protocol.QOS)
        self.depth_pub = self.create_publisher(Image, protocol.DEPTH_TOPIC, protocol.QOS)
        self.info_pub = self.create_publisher(CameraInfo, protocol.INFO_TOPIC, protocol.QOS)
        self.proprio_pub = self.create_publisher(String, protocol.PROPRIO_TOPIC, protocol.QOS)
        self.joint_pub = self.create_publisher(JointState, protocol.JOINT_TOPIC, protocol.QOS)
        self.status_pub = self.create_publisher(String, protocol.STATUS_TOPIC, protocol.QOS)
        self.create_subscription(Float32MultiArray, protocol.ACTION_TOPIC, self.on_action, protocol.QOS)
        self.tf = StaticTransformBroadcaster(self)

        self.finished = self.failed = False
        self.episode = -1
        self.matched_at = None
        self.pending = None  # messages of the observation awaiting its action
        self.records: list[dict] = []
        self.timing = {"capture": [], "publish": [], "roundtrip": [], "env_step": [], "end_to_end": []}
        self.retransmits = 0
        self.progress = self.sent = time.perf_counter()
        self.loop_start = None
        self.create_timer(0.2, self.watchdog)
        self.get_logger().info(f"config {config}, seeds {self.seed}..{self.seed + self.episodes - 1}; "
                               "waiting for the policy node")

    # -------------------------------------------------------------- episodes
    def watchdog(self) -> None:
        now = time.perf_counter()
        if self.finished:
            return
        if now - self.progress > TIMEOUT_S:
            self.get_logger().error("no progress: is rgbd_policy_node running?")
            self.finished = self.failed = True
        elif self.episode < 0:
            observers = (self.rgb_pub, self.depth_pub, self.info_pub, self.proprio_pub)
            if not (all(p.get_subscription_count() for p in observers)
                    and self.count_publishers(protocol.ACTION_TOPIC)):
                self.matched_at = None
            elif self.matched_at is None:
                self.matched_at = now
            elif now - self.matched_at > SETTLE_S:
                self.loop_start = time.perf_counter()
                self.next_episode()
        elif self.pending is not None and now - self.sent > RETRANSMIT_S:
            self.retransmits += 1
            self.send()

    def next_episode(self) -> None:
        self.episode += 1
        seed = self.seed + self.episode
        self.obs, _ = self.env.reset(seed=seed)
        self.rng = noise_rng(seed)
        self.step, self.reward, self.grasp, self.lift, self.actions = 0, 0.0, False, False, []
        self.observe()

    # ---------------------------------------------------------- observations
    def observe(self) -> None:
        start = time.perf_counter()
        rgb, depth, camera = capture_rgbd(self.env, self.rng, IMAGE_HEIGHT, IMAGE_WIDTH)
        captured = time.perf_counter()
        stamp = self.get_clock().now().to_msg()
        if self.episode == 0 and self.step == 0:
            self.send_camera_pose(camera, stamp)
        images = []
        for data, encoding, size in ((rgb, "rgb8", 3), (depth, "32FC1", 4)):
            msg = Image(height=IMAGE_HEIGHT, width=IMAGE_WIDTH, encoding=encoding, step=size * IMAGE_WIDTH)
            msg.header.stamp, msg.header.frame_id = stamp, protocol.CAMERA_FRAME
            msg.data = array("B", data.tobytes())
            images.append(msg)
        info = CameraInfo(height=IMAGE_HEIGHT, width=IMAGE_WIDTH, distortion_model="plumb_bob", d=[0.0] * 5)
        info.header = images[0].header
        cx, cy = camera.cx - 0.5, camera.cy - 0.5  # ROS: pixel centres at integer coordinates
        info.k = [camera.fx, 0.0, cx, 0.0, camera.fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [camera.fx, 0.0, cx, 0.0, 0.0, camera.fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        proprio = String(data=json.dumps({
            "episode": self.episode, "seed": self.seed + self.episode, "step": self.step,
            "stamp": [stamp.sec, stamp.nanosec], **protocol.pack_proprio(self.obs)}))
        joints = JointState(name=ARM_JOINTS, position=[float(v) for v in self.obs[protocol.PROPRIO["q"]]],
                            velocity=[float(v) for v in self.obs[protocol.PROPRIO["qd"]]])
        joints.header.stamp = stamp
        self.joint_pub.publish(joints)
        self.pending = [(self.rgb_pub, images[0]), (self.depth_pub, images[1]),
                        (self.info_pub, info), (self.proprio_pub, proprio)]
        self.observe_start, self.capture_time = start, captured - start
        self.send()
        self.publish_time = self.sent_done - captured

    def send(self) -> None:
        self.sent = time.perf_counter()
        for publisher, msg in self.pending:
            publisher.publish(msg)
        self.sent_done = time.perf_counter()

    def send_camera_pose(self, camera, stamp) -> None:
        transform = TransformStamped()
        transform.header.stamp, transform.header.frame_id = stamp, protocol.WORLD_FRAME
        transform.child_frame_id = protocol.CAMERA_FRAME
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (camera.R @ protocol.GL_TO_OPTICAL).flatten())
        t, r = transform.transform.translation, transform.transform.rotation
        t.x, t.y, t.z = (float(v) for v in camera.t)
        r.w, r.x, r.y, r.z = (float(v) for v in quat)
        self.tf.sendTransform(transform)

    # --------------------------------------------------------------- actions
    def on_action(self, msg: Float32MultiArray) -> None:
        received = time.perf_counter()
        key = msg.layout.dim[0].label if msg.layout.dim else ""
        if self.finished or self.pending is None or key != f"{self.episode}:{self.step}":
            return  # stale or duplicate
        if len(msg.data) != 5 or not np.all(np.isfinite(msg.data)):
            self.get_logger().error("ignoring a malformed action")
            return
        self.pending = None
        action = np.array(msg.data, np.float32)
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        stepped = time.perf_counter()
        for name, value in (("capture", self.capture_time), ("publish", self.publish_time),
                            ("roundtrip", received - self.sent), ("env_step", stepped - received),
                            ("end_to_end", received - self.observe_start)):
            self.timing[name].append(value)
        self.progress = stepped
        self.step += 1
        self.reward += reward
        self.grasp |= info["is_grasped"]
        self.lift |= info["has_lifted"]
        self.actions.append([float(v) for v in action])
        done = terminated or truncated
        self.status_pub.publish(String(data=json.dumps({
            "episode": self.episode, "seed": self.seed + self.episode, "step": self.step,
            "success": info["is_success"], "grasped": info["is_grasped"], "lifted": info["has_lifted"],
            "done": done})))
        if not done:
            self.observe()
            return
        record = {"seed": self.seed + self.episode, "success": bool(info["is_success"]), "grasp": bool(self.grasp),
                  "lift": bool(self.lift), "length": self.step, "reward": float(self.reward)}
        self.get_logger().info(f"episode {self.episode}: {record}")
        self.records.append({**record, "actions": self.actions})
        if self.episode + 1 < self.episodes:
            self.next_episode()
        else:
            self.finish()

    def finish(self) -> None:
        wall = time.perf_counter() - self.loop_start
        steps = sum(r["length"] for r in self.records)
        successes = sum(r["success"] for r in self.records)
        self.get_logger().info(f"done: {successes}/{len(self.records)} successes, {steps / wall:.1f} Hz")
        if self.results_path:
            # The first step of a run includes warm-up (renderer, first inference): reported apart
            summary = {name: {"median": float(1e3 * np.median(v[1:])), "mean": float(1e3 * np.mean(v[1:])),
                              "p95": float(1e3 * np.percentile(v[1:], 95)), "max": float(1e3 * np.max(v[1:]))}
                       for name, v in self.timing.items()}
            Path(self.results_path).write_text(json.dumps({
                "episodes": self.records, "steps": steps, "wall_s": wall, "loop_hz": steps / wall,
                "latency_ms": summary,
                "first_step_ms": float(1e3 * self.timing["end_to_end"][0]), "retransmits": self.retransmits,
                "stalls_over_100ms": int(sum(t > 0.1 for t in self.timing["end_to_end"][1:]))}))
        self.finished = True


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MujocoSimNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        failed = node.failed
        node.env.close()
        node.destroy_node()
        rclpy.try_shutdown()
    if failed:
        raise SystemExit(1)
