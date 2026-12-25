#!/usr/bin/env python
"""End-to-end check: CUDA, MuJoCo, RGB-D rendering, DR, perturbations, scripted solve."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from ur5e_mujoco import UR5ePickPlaceEnv, load_config  # noqa: E402  (selects MUJOCO_GL)
from ur5e_mujoco.scripted import ScriptedPolicy  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def check(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f"[FAIL] {message}")
    print(f"[ OK ] {message}")


def check_cuda() -> None:
    check(torch.cuda.is_available(), f"torch {torch.__version__} sees CUDA {torch.version.cuda}")
    x = torch.randn(256, 256, device="cuda")
    check(bool(torch.isfinite(x @ x).all()), f"GPU compute on {torch.cuda.get_device_name(0)}")


def save_preview(env: UR5ePickPlaceEnv, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.4), layout="constrained")
    for row, (camera, label) in enumerate([("scene", "Third-person view"), ("overhead", "Overhead RGB-D camera")]):
        rgb = env.render_camera(camera, 720, 960)
        depth = env.render_camera(camera, 720, 960, depth=True)
        check(rgb.std() > 10 and np.ptp(depth) > 0.1, f"'{camera}' RGB and depth have content")
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{label}: RGB")
        image = axes[row, 1].imshow(np.clip(depth, 0, 3.0), cmap="viridis")
        axes[row, 1].set_title(f"{label}: depth")
        fig.colorbar(image, ax=axes[row, 1], label="depth (m)", shrink=0.85)
    for ax in axes.flat:
        ax.axis("off")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    check(path.stat().st_size > 0, f"preview saved to {path.relative_to(ROOT)}")


def main() -> None:
    print(f"MuJoCo {mujoco.__version__}, MUJOCO_GL={os.environ['MUJOCO_GL']}")
    check_cuda()

    cfg = load_config(ROOT / "configs" / "dr.yaml")
    cfg.use_rgb = cfg.use_depth = True
    env = UR5ePickPlaceEnv(cfg)
    obs, _ = env.reset(seed=0)
    check(env.observation_space.contains(obs), "reset observation matches the space")
    check(obs["rgb"].shape == (128, 128, 3) and obs["depth"].shape == (128, 128, 1), "RGB/depth observation shapes")

    env.action_space.seed(0)
    for _ in range(20):
        obs = env.step(env.action_space.sample())[0]
    check(env.observation_space.contains(obs), "20 random steps")

    samples = []
    for seed in range(5):
        env.reset(seed=seed)
        samples.append(env.episode_params)
    for key in ("surface_friction", "pad_friction", "cube_mass", "cube_xy", "goal_xy"):
        values = np.array([s[key] for s in samples])
        check(bool(np.all(np.ptp(values, axis=0) > 0)), f"DR randomizes {key}")

    env.reset(seed=1)
    pushed = sum(env.step(np.zeros(5))[4]["perturbation_active"] for _ in range(120))
    check(pushed > 0, f"external force perturbation active for {pushed} steps")
    env.close()

    for name in ("baseline", "dr"):
        env = UR5ePickPlaceEnv(ROOT / "configs" / f"{name}.yaml")
        solved = 0
        for seed in range(10):
            env.reset(seed=seed)
            policy = ScriptedPolicy(env)
            done = False
            while not done:
                *_, terminated, truncated, info = env.step(policy())
                done = terminated or truncated
            solved += info["is_success"]
        print(f"[INFO] scripted policy success, {name}: {solved}/10")
        check(solved >= (10 if name == "baseline" else 5), f"task is solvable ({name})")
        env.close()

    env = UR5ePickPlaceEnv(ROOT / "configs" / "baseline.yaml")
    env.reset(seed=0)
    for _ in range(8):  # move toward the cube so the preview shows a working pose
        env.step(np.array([0.1, -0.7, -0.35, 0.0, -1.0]))
    save_preview(env, ROOT / "outputs" / "milestone1_preview.png")
    env.close()
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
