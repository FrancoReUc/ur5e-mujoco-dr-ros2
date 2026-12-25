#!/usr/bin/env python
"""Closed-loop RGB-D evaluation of a trained policy: JSON, comparison figure and rollout GIF.

One process, CPU inference, one environment at a time. Three observation modes
run on the same seeds: privileged state, RGB-D (headline) and the leaky
position-only ablation. Ground truth is read here for metrics only.
"""

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ur5e_mujoco import UR5ePickPlaceEnv  # noqa: E402
from ur5e_mujoco.env import CUBE_HALF  # noqa: E402
from ur5e_mujoco.perception import IMAGE_HEIGHT, IMAGE_WIDTH, RGBDObservationWrapper, red_mask  # noqa: E402
from ur5e_mujoco.rl import load_policy  # noqa: E402

CONFIGS = {"nominal": "configs/baseline.yaml", "dr_perturbed": "configs/dr.yaml"}
CONFIG_NAMES = {"nominal": "Nominal", "dr_perturbed": "Full DR + pushes"}
MODES = {"privileged": "Privileged state", "rgbd": "RGB-D closed loop",
         "rgbd_leaky": "Ablation: position only (leaky)"}
COLORS = {"privileged": "#0072B2", "rgbd": "#D55E00", "rgbd_leaky": "#999999"}  # Okabe-Ito
ERROR_COLORS = {"nominal": "#009E73", "dr_perturbed": "#CC79A7"}
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e4e4e4"
UNOCCLUDED = 0.9  # red pixels / projected cube silhouette area


def true_position(env) -> np.ndarray:
    base = env.unwrapped
    return base.data.xpos[base._cube_body].copy()


def visible_fraction(env) -> float:
    """Red pixels over the area of the true cube silhouette (metric only)."""
    base = env.unwrapped
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * CUBE_HALF
    rot = base.data.xmat[base._cube_body].reshape(3, 3)
    points = sorted(map(tuple, env.camera.project(true_position(env) + corners @ rot.T)))

    def half(sequence):  # monotone-chain convex hull
        out = []
        for p in sequence:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    <= (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])):
                out.pop()
            out.append(p)
        return out[:-1]

    hull = np.array(half(points) + half(points[::-1]))
    x, y = hull.T
    area = 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    return float(red_mask(env.rgb).sum() / area)


def timed(obj, name: str, store: list):
    original = getattr(obj, name)

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = original(*args, **kwargs)
        store.append(time.perf_counter() - start)
        return result

    setattr(obj, name, wrapper)


def evaluate(model, normalize, mode: str, config: str, seed: int, episodes: int) -> tuple[dict, dict]:
    env = UR5ePickPlaceEnv(ROOT / config)
    if mode != "privileged":
        env = RGBDObservationWrapper(env, leaky=mode == "rgbd_leaky")
    times = {"capture": [], "estimate": [], "policy": []}
    if mode == "rgbd":
        timed(env, "_capture", times["capture"])
        timed(env.tracker, "update", times["estimate"])
    outcomes, rewards = [], []
    errors = {"pre": [], "pre_unoccluded": [], "held": []}
    frames = detected = 0
    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        done, total, grasp, lift = False, 0.0, False, False
        while True:
            if mode == "rgbd":
                det = env.tracker.detection
                if not grasp:  # before the first grasp
                    frames += 1
                    if det is not None:
                        detected += 1
                        error = np.linalg.norm(det.position - true_position(env))
                        errors["pre"].append(error)
                        if visible_fraction(env) >= UNOCCLUDED:
                            errors["pre_unoccluded"].append(error)
                if info.get("is_grasped"):
                    errors["held"].append(np.linalg.norm(env.tracker.position - true_position(env)))
            if done:
                break
            start = time.perf_counter()
            action, _ = model.predict(normalize(obs), deterministic=True)
            times["policy"].append(time.perf_counter() - start)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total += reward
            grasp |= info["is_grasped"]
            lift |= info["has_lifted"]
        outcomes.append((bool(info["is_success"]), bool(grasp), bool(lift)))
        rewards.append(total)
    env.close()

    success, grasp, lift = np.array(outcomes).mean(axis=0)
    result = {"success_rate": float(success), "grasp_rate": float(grasp), "lift_rate": float(lift),
              "mean_reward": float(np.mean(rewards)),
              "successful_seeds": [seed + i for i, o in enumerate(outcomes) if o[0]]}
    raw = {}
    if mode == "rgbd":
        def summary(values):
            mm = 1e3 * np.array(values)
            return {"frames": len(mm), "median_mm": float(np.median(mm)), "mean_mm": float(mm.mean()),
                    "p95_mm": float(np.percentile(mm, 95))}

        result["localization"] = {
            "pre_grasp_unoccluded": summary(errors["pre_unoccluded"]),
            "pre_grasp_all_detections": summary(errors["pre"]),
            "while_grasped_tracker": summary(errors["held"]),
            "pre_grasp_detection_rate": detected / frames,
        }
        mean_ms = {k: 1e3 * float(np.mean(v)) for k, v in times.items()}
        result["latency_ms_per_step"] = {
            "render_rgb_and_depth_plus_simulated_sensor_noise": mean_ms["capture"],
            "cube_estimator": mean_ms["estimate"],
            "policy_cpu": mean_ms["policy"],
            "total_perception_plus_policy": sum(mean_ms.values()),
        }
        raw = {"errors_mm": 1e3 * np.array(errors["pre_unoccluded"])}
    return result, raw


def render_device() -> str:
    """OpenGL renderer behind the camera images (policy inference is on the CPU)."""
    from OpenGL import GL

    context = mujoco.GLContext(8, 8)
    context.make_current()
    name = GL.glGetString(GL.GL_RENDERER).decode()
    context.free()
    return name


def plot(report: dict, errors: dict, path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    width = 0.27
    for k, (mode, name) in enumerate(MODES.items()):
        x = np.arange(len(CONFIGS)) + (k - 1) * (width + 0.015)
        values = [100 * report["results"][c][mode]["success_rate"] for c in CONFIGS]
        left.bar(x, values, width, color=COLORS[mode], label=name,
                 hatch="///" if mode == "rgbd_leaky" else None, edgecolor="white", linewidth=0)
        for xi, value in zip(x, values):
            left.text(xi, value + 1.5, f"{value:.0f}%", ha="center", va="bottom", fontsize=9)
    left.set_xticks(range(len(CONFIGS)), [CONFIG_NAMES[c] for c in CONFIGS])
    left.set_ylim(0, 112)
    left.set_yticks(range(0, 101, 20))
    left.set_ylabel("success rate (%)")
    left.set_title(f"Success over {report['episodes']} seeded episodes", loc="left")
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8.5)

    top = max(np.percentile(e, 99) for e in errors.values())
    bins = np.linspace(0, top, 40)
    for config, values in errors.items():
        stats = report["results"][config]["rgbd"]["localization"]["pre_grasp_unoccluded"]
        right.hist(np.clip(values, 0, top), bins, weights=np.full(len(values), 100 / len(values)),
                   histtype="step", linewidth=2, color=ERROR_COLORS[config],
                   linestyle="-" if config == "nominal" else "--",
                   label=f"{CONFIG_NAMES[config]}: median {stats['median_mm']:.2f} mm, "
                         f"mean {stats['mean_mm']:.2f} mm")
        right.axvline(stats["median_mm"], color=ERROR_COLORS[config], linewidth=1, linestyle=":")
    right.set_xlabel(f"3D cube-centre error (mm); last bin includes all errors above {top:.1f}")
    right.set_ylabel("frames (%)")
    right.set_title("RGB-D localization, pre-grasp, unoccluded", loc="left")
    right.legend(frameon=False, loc="upper right", fontsize=8.5)
    right.set_ylim(0, right.get_ylim()[1] * 1.25)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def composite(env, renderer, title: str, lines: list[str]) -> Image.Image:
    """Left: scene view. Top right: sensor RGB with detection. Bottom right: sensor depth."""
    base = env.unwrapped
    renderer.update_scene(base.data, camera="scene")
    frame = Image.new("RGB", (720, 360))
    frame.paste(Image.fromarray(renderer.render()), (0, 0))

    rgb = Image.fromarray(env.rgb)
    draw = ImageDraw.Draw(rgb)
    det = env.tracker.detection
    if det is not None:
        draw.rectangle(det.bbox, outline=(255, 255, 0), width=3)
    u, v = env.camera.project(env.tracker.position)[0]
    colour = (0, 255, 255) if det is not None else (255, 0, 255)
    draw.line([(u - 16, v), (u + 16, v)], fill=colour, width=3)
    draw.line([(u, v - 16), (u, v + 16)], fill=colour, width=3)
    frame.paste(rgb.resize((240, 180)), (480, 0))

    scaled = np.clip((env.depth - 0.5) / 1.2, 0.0, 1.0)
    colored = (plt.get_cmap("viridis")(scaled)[..., :3] * 255).astype(np.uint8)
    colored[env.depth == 0] = 0
    frame.paste(Image.fromarray(colored).resize((240, 180)), (480, 180))

    draw = ImageDraw.Draw(frame)
    draw.text((8, 6), title, fill=(255, 255, 255))
    for i, line in enumerate(lines):
        draw.text((8, 20 + 14 * i), line, fill=(255, 216, 0))
    state = "kinematic (held)" if env.tracker.held else "vision" if det is not None else "memory (hidden)"
    draw.text((486, 4), f"front_rgbd RGB | {state}", fill=(255, 255, 255))
    draw.text((486, 184), "depth 0.5-1.7 m (viridis)", fill=(255, 255, 255))
    return frame


def shared_palette(frames: list) -> Image.Image:
    """One GIF palette that keeps the small red cube and the overlay colours.

    A plain per-frame median cut merges them into the table because they cover
    few pixels, so their shades get a guaranteed block of entries.
    """
    sample = np.concatenate([np.asarray(f) for f in frames[:: max(1, len(frames) // 12)]])
    base = Image.fromarray(sample).quantize(colors=200, method=Image.Quantize.MEDIANCUT)
    reds = [(r, r // 8, r // 9) for r in range(60, 252, 8)]
    overlays = [(255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 216, 0), (255, 255, 255), (26, 191, 64)]
    colours = base.getpalette()[:600] + [v for colour in reds + overlays for v in colour]
    palette = Image.new("P", (1, 1))
    palette.putpalette(colours)
    return palette


def record(model, normalize, report: dict, path: Path) -> dict:
    """First two successful and first failed seed of the RGB-D run under full DR."""
    first = report["eval_seed"]
    wins = report["results"]["dr_perturbed"]["rgbd"]["successful_seeds"]
    fails = [s for s in range(first, first + report["episodes"]) if s not in wins]
    seeds = sorted(wins[:2] + fails[:1])
    env = RGBDObservationWrapper(UR5ePickPlaceEnv(ROOT / CONFIGS["dr_perturbed"]))
    base = env.unwrapped
    renderer = mujoco.Renderer(base.model, 360, 480)
    frames, durations, shown = [], [], []
    for seed in seeds:
        expected = seed in wins
        obs, info = env.reset(seed=seed)
        done, solved_for = False, 0
        while not done:
            step = base._step_count
            pushes = [f"PUSH on {'cube' if body == base._cube_body else 'arm'}: {np.linalg.norm(force):.1f} N"
                      for body, start, stop, force in base._pulses if start <= step < stop]
            # Stop two seconds into a lasting success; failures play to the end
            if step % 3 == 0 and not (expected and solved_for > 40):
                status = "success" if info["is_success"] else ""
                frames.append(composite(env, renderer, f"RGB-D closed loop, full DR  seed {seed}  {status}", pushes))
                durations.append(150)
            action, _ = model.predict(normalize(obs), deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            solved_for = solved_for + 1 if info["is_success"] else 0
        success = bool(info["is_success"])
        if success != expected:
            raise RuntimeError(f"seed {seed}: replay outcome differs from the evaluation")
        outcome = "SUCCESS" if success else "FAILED"
        frames.append(composite(env, renderer, f"seed {seed}  final outcome: {outcome}", []))
        durations.append(1500)
        shown.append({"seed": seed, "success": success})
    renderer.close()
    env.close()
    palette = shared_palette(frames)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return {"selection": "first two successful and first failed seed under full DR (not random)",
            "size_mb": round(path.stat().st_size / 1e6, 2), "episodes": shown}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "dr_v4_s0" / "latest.zip")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20_000, help="episode i uses seed + i")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    args.checkpoint, args.output_dir = args.checkpoint.resolve(), args.output_dir.resolve()

    model, normalize = load_policy(args.checkpoint, "ppo", "cpu")
    if normalize is None:
        raise SystemExit("missing VecNormalize statistics beside the checkpoint")
    report = {
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "episodes": args.episodes,
        "eval_seed": args.seed,
        "process": "single, sequential, CPU inference",
        "mujoco_gl": os.environ["MUJOCO_GL"],
        "render_device": render_device(),
        "camera": {"name": "front_rgbd", "height": IMAGE_HEIGHT, "width": IMAGE_WIDTH},
        "rgbd_observation": {
            "cube_pos, cube-ee, goal-cube": "from the RGB-D estimate, noisy proprioceptive ee and goal slot",
            "cube_quat": "yaw fitted from RGB-D points (mod 90 deg), upright cube assumed",
            "cube_vel": "zero",
            "grasp_flag": "proprioception (gripper command, stalled opening) + last estimate; "
                          "the simulator's is_grasped/contacts are not used",
        },
        "unoccluded_definition": f"red pixels >= {UNOCCLUDED} x projected true silhouette area",
        "results": {},
    }
    errors = {}
    for label, config in CONFIGS.items():
        report["results"][label] = {}
        for mode in MODES:
            result, raw = evaluate(model, normalize, mode, config, args.seed, args.episodes)
            report["results"][label][mode] = result
            if raw:
                errors[label] = raw["errors_mm"]
            print(label, mode, json.dumps({k: v for k, v in result.items() if k != "successful_seeds"}), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(report, errors, args.output_dir / "m4_rgbd_comparison.png")
    report["gif"] = record(model, normalize, report, args.output_dir / "m4_rgbd_rollout.gif")
    print("gif", json.dumps(report["gif"]))
    (args.output_dir / "m4_rgbd_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
