#!/usr/bin/env python
"""Compare the overhead and front RGB-D cameras at reset and just before the grasp."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from ur5e_mujoco import UR5ePickPlaceEnv  # noqa: E402  (selects MUJOCO_GL)
from ur5e_mujoco.scripted import ScriptedPolicy  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

CAMERAS = ("overhead", "front_rgbd")
SIZE = 480


def cube_pixels(env, renderer, camera) -> int:
    renderer.update_scene(env.data, camera=camera)
    ids = renderer.render()[..., 0]
    return int(np.sum(ids == env.model.geom("cube_geom").id))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=ROOT / "outputs" / "m2_cameras_preview.png")
    args = parser.parse_args()

    env = UR5ePickPlaceEnv(ROOT / "configs" / "baseline.yaml")
    segmenter = mujoco.Renderer(env.model, SIZE, SIZE)
    segmenter.enable_segmentation_rendering()

    # Cube visibility over 50 layouts, as a fraction of its unobstructed pixel count at reset
    ratios = {c: [] for c in CAMERAS}
    for seed in range(50):
        env.reset(seed=seed)
        before = {c: cube_pixels(env, segmenter, c) for c in CAMERAS}
        policy = ScriptedPolicy(env)
        while policy.phase < 2:
            env.step(policy())
        for c in CAMERAS:
            ratios[c].append(cube_pixels(env, segmenter, c) / before[c])
    for c, r in ratios.items():
        print(f"{c}: cube pixels before grasp / at reset: mean {np.mean(r):.2f}, min {np.min(r):.2f}")

    fig, axes = plt.subplots(4, 2, figsize=(9, 16.5), layout="constrained")
    env.reset(seed=args.seed)
    policy = ScriptedPolicy(env)
    for row, moment in enumerate(("at reset", "just before grasp")):
        while row == 1 and policy.phase < 2:
            env.step(policy())
        for col, camera in enumerate(CAMERAS):
            rgb = env.render_camera(camera, SIZE, SIZE)
            depth = env.render_camera(camera, SIZE, SIZE, depth=True)
            axes[2 * row, col].imshow(rgb)
            axes[2 * row, col].set_title(f"{camera}: RGB, {moment}")
            image = axes[2 * row + 1, col].imshow(np.clip(depth, 0.4, 2.0), cmap="viridis", vmin=0.4, vmax=2.0)
            axes[2 * row + 1, col].set_title(f"{camera}: depth, {moment}")
            fig.colorbar(image, ax=axes[2 * row + 1, col], label="depth (m)", shrink=0.8)
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(args.output, dpi=90)
    segmenter.close()
    env.close()
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
