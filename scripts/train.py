#!/usr/bin/env python
"""Train a state-based pick-and-place policy with PPO or SAC (Stable-Baselines3)."""

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per env worker

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.utils import set_random_seed  # noqa: E402
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize  # noqa: E402

from ur5e_mujoco.rl import ALGOS, METRICS, curriculum_level, evaluate_chunked, make_vec_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def hyperparameters(args) -> dict:
    if args.algo == "ppo":
        return dict(
            learning_rate=args.learning_rate or 5e-4, n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=0.95, clip_range=0.2,
            ent_coef=args.ent_coef, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.03,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5),
        )
    return dict(
        learning_rate=args.learning_rate or 3e-4, buffer_size=1_000_000, batch_size=args.batch_size,
        learning_starts=10_000, tau=0.005, gamma=args.gamma, train_freq=1, gradient_steps=4,
        ent_coef="auto", policy_kwargs=dict(net_arch=[256, 256]),
    )


def run_eval(model, args, normalize) -> dict:
    """In-training evaluation in this process (DummyVecEnv): episode ``i`` uses ``eval_seed + i``.

    Never one worker per episode: that exhausted memory next to the training workers.
    """
    return evaluate_chunked(model, args.config, args.eval_seed, args.eval_episodes, args.eval_n_envs, normalize)


class TrainingCallback(BaseCallback):
    """CSV/TensorBoard logging, periodic deterministic evaluation and checkpoints."""

    def __init__(self, args, ckpt_dir: Path, run_dir: Path):
        super().__init__()
        self.args = args
        self.ckpt_dir, self.run_dir = ckpt_dir, run_dir
        self.eval_every = args.eval_every or max(args.timesteps // 20, 1)
        self.next_eval = self.eval_every
        self.snapshot_steps = {"early": int(0.15 * args.timesteps), "mid": int(0.5 * args.timesteps)}
        self.best = (-1.0, -np.inf)
        self.saved: dict[str, dict] = {}
        self.last_log = 0

    def _on_training_start(self) -> None:
        self.start = time.time()
        for name, fields in (
            ("progress", ["timesteps", "time_s", "ep_reward_mean", "ep_len_mean", "success_rate"]),
            ("eval", ["timesteps", "time_s", *METRICS]),
        ):
            with (self.run_dir / f"{name}.csv").open("w", newline="") as file:
                csv.writer(file).writerow(fields)

    def _append(self, name: str, row: list) -> None:
        with (self.run_dir / f"{name}.csv").open("a", newline="") as file:
            csv.writer(file).writerow(row)

    def _save(self, name: str) -> None:
        self.model.save(self.ckpt_dir / f"{name}.zip")
        self.model.get_vec_normalize_env().save(str(self.ckpt_dir / f"{name}_vecnormalize.pkl"))
        self.saved[name] = {"timesteps": self.num_timesteps}

    def _log_progress(self) -> None:
        episodes = self.model.ep_info_buffer
        if not episodes or self.num_timesteps == self.last_log:
            return
        self.last_log = self.num_timesteps
        self._append("progress", [
            self.num_timesteps, round(time.time() - self.start, 1),
            float(np.mean([e["r"] for e in episodes])), float(np.mean([e["l"] for e in episodes])),
            float(np.mean(self.model.ep_success_buffer)),
        ])

    def _evaluate(self) -> None:
        metrics = run_eval(self.model, self.args, self.model.get_vec_normalize_env().normalize_obs)
        elapsed = time.time() - self.start
        self._append("eval", [self.num_timesteps, round(elapsed, 1), *(metrics[k] for k in METRICS)])
        for key, value in metrics.items():
            self.logger.record(f"eval/{key}", value)
        self.logger.dump(self.num_timesteps)
        print(f"[eval] steps {self.num_timesteps:>9} t {elapsed:6.1f}s  " +
              "  ".join(f"{k} {metrics[k]:.2f}" for k in METRICS), flush=True)
        score = (metrics["success_rate"], metrics["mean_reward"])
        if score > self.best:
            self.best = score
            self._save("best")
            self.saved["best"].update(metrics)

    def _on_rollout_start(self) -> None:
        if self.args.dr_curriculum_frac > 0:  # training env only; eval stays at full DR
            level = curriculum_level(self.num_timesteps, self.args.timesteps, self.args.dr_curriculum_frac)
            self.training_env.env_method("set_dr_level", level)
            self.logger.record("train/dr_level", level)

    def _on_step(self) -> bool:
        for name, at in list(self.snapshot_steps.items()):
            if self.num_timesteps >= at:
                self._save(name)
                del self.snapshot_steps[name]
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self._evaluate()
        if self.args.algo == "sac" and self.num_timesteps - self.last_log >= 5000:
            self._log_progress()
        return True

    def _on_rollout_end(self) -> None:
        if self.args.algo == "ppo":
            self._log_progress()

    def _on_training_end(self) -> None:
        self._evaluate()  # the weights after the last update
        self._save("latest")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--algo", choices=ALGOS, default="ppo")
    parser.add_argument("--timesteps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--n-envs", type=int, default=24)
    parser.add_argument("--n-steps", type=int, default=256, help="PPO steps per env per update")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--n-epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--eval-every", type=int, help="default: timesteps / 20")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=10_000, help="model selection seeds")
    parser.add_argument("--eval-n-envs", type=int, default=1,
                        help="eval envs stepped together, all in the training process")
    parser.add_argument("--dr-curriculum-frac", type=float, default=0.0,
                        help="ramp DR, noise and pushes from 0 to full over this fraction of training")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not 0.0 <= args.dr_curriculum_frac <= 1.0:
        parser.error("--dr-curriculum-frac must be in [0, 1]")
    if args.dr_curriculum_frac > 0 and args.algo != "ppo":
        parser.error("--dr-curriculum-frac is only supported with ppo")
    if args.eval_episodes < 1 or args.eval_n_envs < 1:
        parser.error("--eval-episodes and --eval-n-envs must be at least 1")

    ckpt_dir = ROOT / "checkpoints" / args.run_name
    run_dir = ROOT / "outputs" / "runs" / args.run_name
    tb_dir = ROOT / "outputs" / "tb" / args.run_name
    if (ckpt_dir / "latest.zip").exists() and not args.overwrite:
        raise SystemExit(f"{ckpt_dir} already has a run; pick another --run-name or pass --overwrite")
    for path in (ckpt_dir, run_dir, tb_dir):
        path.mkdir(parents=True, exist_ok=True)
    for old in tb_dir.glob("events.*"):
        old.unlink()

    set_random_seed(args.seed, using_cuda=args.device == "cuda")
    torch.set_num_threads(4)
    train_env = make_vec_env(args.config, args.n_envs)
    train_env.seed(args.seed)
    train_env = VecNormalize(VecMonitor(train_env), norm_obs=True, norm_reward=True,
                             gamma=args.gamma, clip_obs=10.0)
    if args.dr_curriculum_frac > 0:  # before learn() does the first reset
        train_env.env_method("set_dr_level", 0.0)

    params = hyperparameters(args)
    model = ALGOS[args.algo]("MlpPolicy", train_env, seed=args.seed, device=args.device, **params)
    model.set_logger(configure(str(tb_dir), ["tensorboard"]))

    callback = TrainingCallback(args, ckpt_dir, run_dir)
    meta = {
        "run_name": args.run_name, "algo": args.algo, "config": str(args.config), "seed": args.seed,
        "requested_timesteps": args.timesteps, "n_envs": args.n_envs,
        "dr_curriculum_frac": args.dr_curriculum_frac,
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
        "hyperparameters": params, "vec_normalize": {"obs": True, "reward": True, "clip_obs": 10.0},
        "eval_episodes": args.eval_episodes, "eval_seed": args.eval_seed,
        "git_commit": subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=ROOT, capture_output=True,
                                     text=True).stdout.strip(),
    }
    start = time.time()
    try:
        model.learn(args.timesteps, callback=callback)
    finally:
        train_env.close()
    meta.update(timesteps=model.num_timesteps, wall_clock_s=round(time.time() - start, 1),
                checkpoints=callback.saved)
    for directory in (ckpt_dir, run_dir):
        (directory / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {model.num_timesteps} steps in {meta['wall_clock_s']}s -> {ckpt_dir}")


if __name__ == "__main__":
    main()
