#!/usr/bin/env python
"""Architecture diagram of the ROS 2 closed loop: outputs/m5_ros2_architecture.png."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#666666", "#1a1a1a"  # Okabe-Ito


def box(ax, x, y, w, h, colour, title, lines):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                linewidth=2, edgecolor=colour, facecolor=colour + "14"))
    ax.text(x + w / 2, y + h - 4, title, ha="center", va="center", fontsize=12.5, weight="bold",
            color=colour, family="monospace")
    ax.text(x + w / 2, y + (h - 7) / 2, "\n".join(lines), ha="center", va="center", fontsize=10,
            color=INK, linespacing=1.7)


def arrow(ax, start, end, colour, style="-"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": 1.8, "linestyle": style,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 16})


def main() -> None:
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 66)
    ax.axis("off")
    ax.text(1, 63, "ROS 2 Jazzy closed loop (lock step: one simulation step per action)",
            fontsize=14, weight="bold", color=INK)

    box(ax, 1, 20, 32, 36, BLUE, "mujoco_sim_node",
        ["MuJoCo UR5e + 2F-85", "front_rgbd camera, 640x480", "DR noise and force pushes", "seeded episodes"])
    box(ax, 97, 20, 32, 36, ORANGE, "rgbd_policy_node",
        ["cube estimate from RGB-D", "(perception.py)", "ONNX policy, CPU", "no ground-truth cube pose"])

    topics = [("/front_rgbd/image_raw", "Image, rgb8"),
              ("/front_rgbd/depth/image_raw", "Image, 32FC1, metres"),
              ("/front_rgbd/camera_info  +  /tf_static", "intrinsics and camera pose"),
              ("/ur5e/proprio", "String (JSON): joints, end effector, gripper, goal")]
    for i, (name, kind) in enumerate(topics):
        y = 52 - 7.5 * i
        arrow(ax, (33, y), (97, y), BLUE)
        ax.text(65, y + 0.9, name, ha="center", va="bottom", fontsize=10.5, family="monospace", color=INK)
        ax.text(65, y - 0.9, kind, ha="center", va="top", fontsize=9, color=GREY)

    # action: back from the policy to the simulator
    ax.plot([113, 113], [20, 12], color=ORANGE, linewidth=1.8)
    ax.plot([113, 25], [12, 12], color=ORANGE, linewidth=1.8)
    arrow(ax, (25, 12), (25, 20), ORANGE)
    ax.text(69, 12.9, "/ur5e/action", ha="center", va="bottom", fontsize=10.5, family="monospace", color=INK)
    ax.text(69, 11.1, "Float32MultiArray: dx, dy, dz, dyaw, gripper", ha="center", va="top", fontsize=9,
            color=GREY)

    # monitoring outputs
    ax.plot([9, 9], [20, 4], color=GREEN, linewidth=1.8, linestyle="--")
    arrow(ax, (9, 4), (33, 4), GREEN, "--")
    ax.text(35, 5.4, "/joint_states", va="center", fontsize=10.5, family="monospace", color=INK)
    ax.text(35, 2.2, "/ur5e/episode_status", va="center", fontsize=10.5, family="monospace", color=INK)
    ax.text(62, 3.8, "monitoring only: the policy node does not subscribe", va="center", fontsize=9.5,
            color=GREY)

    fig.savefig(ROOT / "outputs" / "m5_ros2_architecture.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
