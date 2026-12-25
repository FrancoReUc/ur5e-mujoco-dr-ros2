#!/usr/bin/env python
"""Deterministic evaluation of a checkpoint on one or more configs."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ur5e_mujoco import UR5ePickPlaceEnv  # noqa: E402
from ur5e_mujoco.rl import ALGOS, evaluate_chunked, load_policy  # noqa: E402


def record(model, normalize, config, seeds, path: Path) -> None:
    """Third-person rollout at 10 fps (every 2nd control step), GIF or MP4."""
    env = UR5ePickPlaceEnv(config)
    frames = []
    for episode, seed in enumerate(seeds):
        obs, info = env.reset(seed=seed)
        done, step, solved_for = False, 0, 0
        while not done and solved_for < 20:  # stop one second after success
            if step % 2 == 0:
                frame = Image.fromarray(env.render_camera("scene", 300, 400))
                label = f"episode {episode + 1}" + ("  success" if info["is_success"] else "")
                ImageDraw.Draw(frame).text((8, 6), label, fill=(255, 255, 255))
                frames.append(frame)
            action, _ = model.predict(obs if normalize is None else normalize(obs), deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            solved_for = solved_for + 1 if info["is_success"] else 0
            step += 1
    env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gif":
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    else:
        import imageio.v2 as imageio

        imageio.mimsave(path, [np.asarray(f) for f in frames], fps=10, macro_block_size=4)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", help="result keys, one per config")
    parser.add_argument("--algo", choices=ALGOS, help="default: from meta.json beside the checkpoint")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20_000, help="episode i uses seed + i")
    parser.add_argument("--output", type=Path, help="JSON file")
    parser.add_argument("--video", type=Path, help=".gif or .mp4, recorded on the first config")
    parser.add_argument("--video-episodes", type=int, default=3)
    parser.add_argument("--n-envs", type=int, default=1,
                        help="episodes simulated at once, all in this process; does not change seeds")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    meta_path = checkpoint.with_name("meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    algo = args.algo or meta.get("algo")
    if algo is None:
        parser.error("no meta.json beside the checkpoint; pass --algo")
    labels = args.labels or [Path(c).stem for c in args.config]
    if len(labels) != len(args.config):
        parser.error("--labels needs one entry per --config")

    model, normalize = load_policy(checkpoint, algo, args.device)
    results = {}
    for label, config in zip(labels, args.config):
        metrics = evaluate_chunked(model, config, args.seed, args.episodes, args.n_envs, normalize)
        results[label] = {"config": str(config), **metrics}
        print(label, json.dumps(results[label]))

    report = {
        "algo": algo,
        "train_timesteps": meta.get("timesteps"),
        "train_seed": meta.get("seed"),
        "train_wall_clock_s": meta.get("wall_clock_s"),
        "checkpoint": str(checkpoint),
        "checkpoint_timesteps": meta.get("checkpoints", {}).get(checkpoint.stem, {}).get("timesteps"),
        "episodes": args.episodes,
        "eval_seed": args.seed,
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.video:
        record(model, normalize, args.config[0], range(args.seed, args.seed + args.video_episodes), args.video)


if __name__ == "__main__":
    main()
