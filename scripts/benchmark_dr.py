#!/usr/bin/env python
"""3-seed Baseline vs DR benchmark: evaluation JSON, comparison figure and rollout GIF."""

import argparse
import csv
import json
import os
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
from ur5e_mujoco.rl import METRICS, evaluate, load_policy, make_vec_env  # noqa: E402

GROUPS = {"baseline": ["baseline_ppo", "baseline_s1", "baseline_s2"], "dr": ["dr_s0", "dr_s1", "dr_s2"]}
NAMES = {"baseline": "Baseline", "dr": "DR"}
CONFIGS = {"nominal": "configs/baseline.yaml", "dr_perturbed": "configs/dr.yaml"}
CONFIG_NAMES = {"nominal": "Nominal", "dr_perturbed": "DR + perturbations"}
COLORS = {"baseline": "#0072B2", "dr": "#D55E00"}  # Okabe-Ito
MARKERS = {"baseline": "o", "dr": "s"}
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e4e4e4"


# ------------------------------------------------------------------ evaluation
def evaluate_chunked(model, normalize, config: str, seed: int, episodes: int, n_envs: int) -> dict:
    """``rl.evaluate`` in batches; episode ``i`` is still reset with ``seed + i``."""
    totals = dict.fromkeys(METRICS, 0.0)
    for start in range(0, episodes, n_envs):
        n = min(n_envs, episodes - start)
        venv = make_vec_env(ROOT / config, n)
        metrics = evaluate(model, venv, seed + start, normalize)
        venv.close()
        for key in METRICS:
            totals[key] += metrics[key] * n
    return {key: value / episodes for key, value in totals.items()}


def aggregate(runs: dict) -> dict:
    out = {}
    for group, names in GROUPS.items():
        out[group] = {}
        for label in CONFIGS:
            values = {k: np.array([runs[n]["results"][label][k] for n in names]) for k in METRICS}
            out[group][label] = {
                k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for k, v in values.items()
            }
    return out


def benchmark(args) -> dict:
    runs = {}
    for group, names in GROUPS.items():
        for name in names:
            checkpoint = ROOT / "checkpoints" / name / "best.zip"
            stats = checkpoint.with_name("best_vecnormalize.pkl")
            if not stats.exists():
                raise SystemExit(f"missing {stats}")
            meta = json.loads(checkpoint.with_name("meta.json").read_text())
            model, normalize = load_policy(checkpoint, meta["algo"], args.device)
            results = {}
            for label, config in CONFIGS.items():
                results[label] = evaluate_chunked(model, normalize, config, args.seed, args.episodes, args.n_envs)
                print(f"{name:13s} {label:13s} {json.dumps(results[label])}", flush=True)
            final = end_state(model, normalize, CONFIGS["nominal"], args.seed, 20)
            print(f"{name:13s} end state     {json.dumps(final)}", flush=True)
            runs[name] = {
                "group": group,
                "train_seed": meta["seed"],
                "train_config": meta["config"],
                "train_timesteps": meta["timesteps"],
                "train_wall_clock_s": meta["wall_clock_s"],
                "checkpoint": str(checkpoint.relative_to(ROOT)),
                "vecnormalize": str(stats.relative_to(ROOT)),
                "checkpoint_timesteps": meta["checkpoints"]["best"]["timesteps"],
                "results": results,
                "end_state_nominal": final,
            }
    return {
        "eval_seed": args.seed,
        "episodes": args.episodes,
        "seed_rule": "episode i is reset with eval_seed + i, identical for every policy and config",
        "std": "sample standard deviation (ddof=1) over the 3 training seeds",
        "configs": CONFIGS,
        "device": args.device,
        "total_train_wall_clock_s": round(sum(r["train_wall_clock_s"] for r in runs.values()), 1),
        "runs": runs,
        "aggregate": aggregate(runs),
    }


def end_state(model, normalize, config: str, seed: int, episodes: int) -> dict:
    """Where the cube is at the last step: shows how a policy fails or succeeds."""
    env = UR5ePickPlaceEnv(ROOT / config)
    finals = [rollout(env, model, normalize, seed + i)["final"] for i in range(episodes)]
    env.close()
    return {
        "episodes": episodes,
        "grasped_at_end": float(np.mean([f["is_grasped"] for f in finals])),
        "cube_in_goal_zone_on_table": float(np.mean([f["is_placed"] for f in finals])),
        "median_goal_distance_m": float(np.median([f["goal_distance"] for f in finals])),
        "median_cube_height_m": float(np.median([f["cube_height"] for f in finals])),
    }


# ---------------------------------------------------------------------- figure
def training_curve(name: str) -> tuple[np.ndarray, np.ndarray]:
    with (ROOT / "outputs" / "runs" / name / "eval.csv").open() as file:
        rows = list(csv.DictReader(file))
    return (np.array([float(r["timesteps"]) for r in rows]),
            np.array([float(r["success_rate"]) for r in rows]))


def plot(report: dict, path: Path) -> None:
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

    for group, names in GROUPS.items():
        curves = [training_curve(n) for n in names]
        steps = curves[0][0]
        if any(not np.array_equal(steps, s) for s, _ in curves):
            raise SystemExit(f"{group}: eval.csv timesteps differ between seeds")
        values = 100 * np.stack([v for _, v in curves])
        left.fill_between(steps / 1e6, values.min(0), values.max(0), color=COLORS[group], alpha=0.18, lw=0)
        train_on = "nominal" if group == "baseline" else "DR + perturbations"
        left.plot(steps / 1e6, values.mean(0), color=COLORS[group], lw=2, marker=MARKERS[group], ms=5,
                  label=f"{NAMES[group]} (evaluated on {train_on})")
    left.set_xlabel("Environment steps (millions)")
    left.set_ylabel("Success rate (%)")
    left.set_title("Training: each on its own config\n(mean of 3 seeds, band = min to max, 20 episodes)",
                   loc="left", fontsize=11)
    left.legend(frameon=False, loc="lower right")

    width = 0.36
    for offset, group in zip((-width / 2 - 0.01, width / 2 + 0.01), GROUPS):
        for i, label in enumerate(CONFIGS):
            per_seed = np.array([100 * report["runs"][n]["results"][label]["success_rate"] for n in GROUPS[group]])
            stat = report["aggregate"][group][label]["success_rate"]
            mean, std, x = 100 * stat["mean"], 100 * stat["std"], i + offset
            right.bar(x, mean, width, color=COLORS[group], alpha=0.55, label=NAMES[group] if i == 0 else None)
            right.errorbar(x, mean, yerr=std, color=INK, lw=1.5, capsize=5)
            right.plot(x + np.array([-0.1, 0.0, 0.1]), per_seed, MARKERS[group], ms=8, mfc=COLORS[group],
                       mec="white", mew=1.5, ls="none", clip_on=False, zorder=4)
            right.text(x, 122, f"{mean:.1f}\n± {std:.1f}", ha="center", va="center", color=INK, fontsize=10)
    right.set_xticks(range(len(CONFIGS)), [CONFIG_NAMES[c] for c in CONFIGS])
    right.set_xlabel("Evaluation config")
    right.set_ylabel("Success rate (%)")
    right.set_title(f"Held-out evaluation, {report['episodes']} episodes × 3 seeds\n"
                    "(bar = mean, whisker = ±1 std, points = seeds)", loc="left", fontsize=11)
    right.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.27), ncols=2)

    for ax in (left, right):
        ax.set_ylim(-3, 106 if ax is left else 130)  # room for labels and whiskers
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("PPO pick-and-place: Baseline vs Domain Randomization (3M steps per seed)")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


# ------------------------------------------------------------------------- GIF
def push_names(env) -> list[str]:
    active = []
    for body, start, stop, force in env._pulses:
        if start <= env._step_count < stop:
            who = "cube" if body == env._cube_body else "arm"
            active.append((body, who, force))
    return active


def draw_frame(env, renderer, title: str, pushes: list) -> Image.Image:
    """Scene camera with a yellow arrow along each active external force."""
    renderer.update_scene(env.data, camera="scene")
    scene = renderer.scene
    for body, who, force in pushes:
        start = env.data.xpos[body] + [0.0, 0.0, 0.06]
        length = 0.22 if who == "arm" else 0.16
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array([1.0, 0.85, 0.0, 1.0], np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, start,
                             start + length * force / np.linalg.norm(force))
        scene.ngeom += 1
    frame = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(frame)
    draw.text((8, 6), title, fill=(255, 255, 255))
    if pushes:
        text = "  ".join(f"PUSH on {who}: {np.linalg.norm(f):.1f} N" for _, who, f in pushes)
        draw.text((8, 20), f"{text}  (half speed)", fill=(255, 216, 0))
    return frame


def rollout(env, model, normalize, seed: int, on_step=None) -> dict:
    """Full-length episode, so success is judged exactly as in the benchmark."""
    obs, info = env.reset(seed=seed)
    done, solved_at, pushes = False, None, []
    while not done:
        if on_step:
            on_step(env, info, solved_at)
        active = push_names(env)
        pushes += [(env._step_count, who, float(np.linalg.norm(f))) for _, who, f in active]
        action, _ = model.predict(normalize(obs), deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if info["is_success"] and solved_at is None:
            solved_at = env._step_count
    return {"success": info["is_success"], "solved_at": solved_at, "pushes": pushes, "final": info}


def record(report: dict, args, path: Path) -> dict:
    """Best DR seed (success, then reward), shown under the strongest pushes.

    Successful episodes are preferred; if the policy has none, failures are shown
    and labelled as such.
    """
    def score(name):
        result = report["runs"][name]["results"]["dr_perturbed"]
        return result["success_rate"], result["mean_reward"]

    best = max(GROUPS["dr"], key=score)
    model, normalize = load_policy(ROOT / report["runs"][best]["checkpoint"], "ppo", args.device)
    env = UR5ePickPlaceEnv(ROOT / CONFIGS["dr_perturbed"])
    p = env.cfg.perturbation
    limits = {"cube": p.cube_force[1], "arm": p.arm_force[1]}

    candidates = []
    for i in range(report["episodes"]):
        result = rollout(env, model, normalize, report["eval_seed"] + i)
        end = result["solved_at"] if result["success"] else env.cfg.max_episode_steps
        before = [x for x in result["pushes"] if x[0] < end]
        if {who for _, who, _ in before} == {"cube", "arm"}:
            candidates.append((result["success"], sum(f / limits[who] for _, who, f in before), i))
    chosen = sorted(i for *_, i in sorted(candidates, reverse=True)[: args.gif_episodes])
    n_success = sum(success for success, _, i in candidates if i in chosen)

    frames, durations, shown = [], [], []
    renderer = mujoco.Renderer(env.model, 300, 400)
    for i in chosen:
        seed = report["eval_seed"] + i

        def capture(env, info, solved_at, i=i, seed=seed):
            if solved_at is not None and env._step_count > solved_at + 20:
                return  # stop one second after success
            pushes = push_names(env)
            if pushes or env._step_count % 2 == 0:  # every step during a push: half speed
                if info["is_success"]:
                    status = "  success"
                elif env._step_count >= env.cfg.max_episode_steps - 20:
                    status = "  NOT placed"
                else:
                    status = ""
                frames.append(draw_frame(env, renderer, f"{best}  seed {seed}{status}", pushes))
                durations.append(100)

        result = rollout(env, model, normalize, seed, capture)
        if not result["success"]:  # hold the final state so the failure is visible
            frames.append(draw_frame(env, renderer, f"{best}  seed {seed}  FAILED: not placed", []))
            durations.append(1500)
        shown.append({"episode_index": i, "eval_seed": seed, "success": result["success"],
                      "success_step": result["solved_at"]})
    renderer.close()
    env.close()

    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    info = {"policy": best, "path": str(path.relative_to(ROOT)), "size_mb": round(path.stat().st_size / 1e6, 2),
            "selection": "strongest cube + arm pushes, successful episodes first (not random); "
                         f"{n_success} of {len(chosen)} shown succeed",
            "episodes": shown}
    print(f"saved {path}: {json.dumps(info)}")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20_000, help="episode i uses seed + i")
    parser.add_argument("--n-envs", type=int, default=20, help="parallel eval envs; does not change seeds")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gif-episodes", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "m3_dr_benchmark.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "outputs" / "m3_dr_comparison.png")
    parser.add_argument("--gif", type=Path, default=ROOT / "outputs" / "dr_perturbed_rollout.gif")
    parser.add_argument("--reuse-results", action="store_true", help="redraw from the existing JSON")
    args = parser.parse_args()
    args.output, args.figure, args.gif = (p.resolve() for p in (args.output, args.figure, args.gif))

    report = json.loads(args.output.read_text()) if args.reuse_results else benchmark(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    plot(report, args.figure)
    report["gif"] = record(report, args, args.gif)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
