#!/usr/bin/env python
"""What does a policy do at the end of an episode? Reward by stage, end state, gripper output."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ur5e_mujoco import UR5ePickPlaceEnv  # noqa: E402
from ur5e_mujoco.rl import load_policy  # noqa: E402

STAGES = ("reach", "dropped", "grasp", "carry", "placed", "success")
TAIL = 20  # steps averaged for the end state
GAMMA = 0.99


def stage_of(info: dict) -> str:
    if info["is_success"]:
        return "success"
    if info["has_lifted"] and info["is_placed"]:
        return "placed"
    if info["is_grasped"]:
        return "carry" if info["has_lifted"] else "grasp"
    return "dropped" if info["has_lifted"] else "reach"


def _init(checkpoint: str, config: str) -> None:
    global MODEL, NORMALIZE, ENV
    torch.set_num_threads(1)
    MODEL, NORMALIZE = load_policy(checkpoint, "ppo", "cpu")
    ENV = UR5ePickPlaceEnv(config)


def _episode(seed: int) -> dict:
    obs, info = ENV.reset(seed=seed)
    reward_by_stage = dict.fromkeys(STAGES, 0.0)
    steps_by_stage = dict.fromkeys(STAGES, 0)
    penalty = total = discounted = 0.0
    rows, done, step = [], False, 0
    grasped = lifted = False
    while not done:
        x = obs if NORMALIZE is None else NORMALIZE(obs)
        with torch.no_grad():
            dist = MODEL.policy.get_distribution(torch.as_tensor(x[None], dtype=torch.float32)).distribution
        raw = dist.mean[0].numpy()
        action = np.clip(raw, -1.0, 1.0)
        obs, reward, terminated, truncated, info = ENV.step(action)
        done = terminated or truncated
        stage = stage_of(info)
        cost = 0.01 * float(np.sum(action[:4] ** 2))
        reward_by_stage[stage] += reward + cost
        steps_by_stage[stage] += 1
        penalty -= cost
        total += reward
        discounted += GAMMA**step * reward
        grasped |= info["is_grasped"]
        lifted |= info["has_lifted"]
        left, right = ENV._pad_contacts()
        rows.append({
            "reward": reward,
            "is_grasped": info["is_grasped"],
            "pad_contact": left or right,
            "is_placed": info["is_placed"],
            "cube_height": info["cube_height"],
            "goal_distance": info["goal_distance"],
            "gripper_cmd": action[4],
            "gripper_raw_mean": raw[4],
            "gripper_opening": 1.0 - np.mean(ENV.data.qpos[ENV._drivers]) / 0.8,
        })
        step += 1
    tail = rows[-TAIL:]
    return {
        "seed": seed,
        "success": bool(info["is_success"]),
        "grasp": bool(grasped),
        "lift": bool(lifted),
        "episode_reward": total,
        "discounted_return": discounted,
        "reward_by_stage": reward_by_stage,
        "steps_by_stage": steps_by_stage,
        "action_penalty": penalty,
        "final": {k: float(v) for k, v in rows[-1].items()},
        "tail": {k: float(np.mean([r[k] for r in tail])) for k in rows[0]},
        "min_gripper_raw_mean_while_lifted_and_grasped": min(
            (float(r["gripper_raw_mean"]) for r in rows if r["is_grasped"] and r["cube_height"] > 0.01),
            default=None,
        ),
    }


def diagnose(checkpoint: Path, config: str, seed: int = 20_000, episodes: int = 100, workers: int = 1) -> dict:
    seeds = range(seed, seed + episodes)
    if workers == 1:  # default: stay in this process, a large pool can exhaust memory
        _init(str(checkpoint), str(ROOT / config))
        eps = [_episode(s) for s in seeds]
        ENV.close()
    else:
        with mp.get_context("spawn").Pool(workers, _init, (str(checkpoint), str(ROOT / config))) as pool:
            eps = pool.map(_episode, seeds)
    mean = lambda values: float(np.mean(values))  # noqa: E731
    keys = eps[0]["final"]
    final_height = np.array([e["final"]["cube_height"] for e in eps])
    final_dist = np.array([e["final"]["goal_distance"] for e in eps])
    held = np.array([e["final"]["is_grasped"] for e in eps]) > 0.5
    released = np.array([e["final"]["pad_contact"] for e in eps]) < 0.5
    model, _ = load_policy(checkpoint, "ppo", "cpu")
    return {
        "checkpoint": str(Path(checkpoint).relative_to(ROOT)),
        "config": config,
        "episodes": episodes,
        "eval_seed": seed,
        "success_rate": mean([e["success"] for e in eps]),
        "grasp_rate": mean([e["grasp"] for e in eps]),
        "lift_rate": mean([e["lift"] for e in eps]),
        "mean_reward": mean([e["episode_reward"] for e in eps]),
        "mean_discounted_return": mean([e["discounted_return"] for e in eps]),
        "reward_by_stage_per_episode": {s: mean([e["reward_by_stage"][s] for e in eps]) for s in STAGES},
        "steps_by_stage_per_episode": {s: mean([e["steps_by_stage"][s] for e in eps]) for s in STAGES},
        "action_penalty_per_episode": mean([e["action_penalty"] for e in eps]),
        "final_step_mean": {k: mean([e["final"][k] for e in eps]) for k in keys},
        f"last_{TAIL}_steps_mean": {k: mean([e["tail"][k] for e in eps]) for k in keys},
        "end_state_fractions": {
            "held_in_goal_zone_on_table": float(np.mean(held & (final_dist < 0.05) & (final_height < 0.01))),
            "held_above_goal_zone": float(np.mean(held & (final_dist < 0.05) & (final_height >= 0.01))),
            "held_outside_goal_zone": float(np.mean(held & (final_dist >= 0.05))),
            "released_in_goal_zone_on_table": float(np.mean(released & (final_dist < 0.05) & (final_height < 0.01))),
            "released_elsewhere": float(np.mean(released & ~((final_dist < 0.05) & (final_height < 0.01)))),
        },
        "median_final_goal_distance_m": float(np.median(final_dist)),
        "median_final_cube_height_m": float(np.median(final_height)),
        "median_min_gripper_raw_mean_while_held_aloft": float(np.median([
            e["min_gripper_raw_mean_while_lifted_and_grasped"] for e in eps
            if e["min_gripper_raw_mean_while_lifted_and_grasped"] is not None] or [np.nan])),
        "policy_action_std": model.policy.log_std.exp().detach().numpy().round(4).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="checkpoint directory names")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for run in args.runs:
        for config in ("configs/baseline.yaml", "configs/dr.yaml"):
            key = f"{run}/{Path(config).stem}"
            report[key] = diagnose(ROOT / "checkpoints" / run / "best.zip", config)
            print(key, json.dumps(report[key], indent=1), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
