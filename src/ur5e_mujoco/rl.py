"""Helpers shared by training and evaluation: env factory, policy loading, metrics."""

import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from .env import UR5ePickPlaceEnv

ALGOS = {"ppo": PPO, "sac": SAC}
METRICS = ("success_rate", "grasp_rate", "lift_rate", "mean_reward", "mean_ep_len")


def make_vec_env(config: str | Path, n_envs: int, subproc: bool = True) -> VecEnv:
    factories = [lambda config=str(config): UR5ePickPlaceEnv(config) for _ in range(n_envs)]
    return SubprocVecEnv(factories) if subproc and n_envs > 1 else DummyVecEnv(factories)


def curriculum_level(timesteps: int, total: int, frac: float) -> float:
    """DR strength: linear 0 -> 1 over the first ``frac`` of training; always 1 if off."""
    return 1.0 if frac <= 0 else min(timesteps / (frac * total), 1.0)


def evaluate(model, venv: VecEnv, seed: int, normalize=None) -> dict:
    """One deterministic episode per sub-env; episode ``i`` is reset with ``seed + i``.

    ``success_rate`` is judged on the final state; grasp and lift count if they
    happened at any step. ``venv`` must be an unwrapped (raw reward) VecEnv.
    """
    n = venv.num_envs
    venv.seed(seed)
    obs = venv.reset()
    active = np.ones(n, bool)
    reward, length = np.zeros(n), np.zeros(n, int)
    grasp, lift, success = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    while active.any():
        inputs = obs if normalize is None else normalize(obs)
        action, _ = model.predict(inputs, deterministic=True)
        obs, rewards, dones, infos = venv.step(action)
        for i in np.flatnonzero(active):
            reward[i] += rewards[i]
            length[i] += 1
            grasp[i] |= infos[i]["is_grasped"]
            lift[i] |= infos[i]["has_lifted"]
            if dones[i]:
                success[i] = infos[i]["is_success"]
                active[i] = False
    return {
        "success_rate": float(success.mean()),
        "grasp_rate": float(grasp.mean()),
        "lift_rate": float(lift.mean()),
        "mean_reward": float(reward.mean()),
        "mean_ep_len": float(length.mean()),
    }


def evaluate_chunked(model, config: str | Path, seed: int, episodes: int, n_envs: int = 1, normalize=None) -> dict:
    """``evaluate`` over ``episodes`` episodes, at most ``n_envs`` at a time in this process.

    Episode ``i`` is still reset with ``seed + i``. One process by default: a
    worker per episode exhausts memory.
    """
    totals = dict.fromkeys(METRICS, 0.0)
    for start in range(0, episodes, n_envs):
        n = min(n_envs, episodes - start)
        venv = make_vec_env(config, n, subproc=False)
        metrics = evaluate(model, venv, seed + start, normalize)
        venv.close()
        for key in METRICS:
            totals[key] += metrics[key] * n
    return {key: value / episodes for key, value in totals.items()}


def load_policy(checkpoint: str | Path, algo: str, device: str = "cuda"):
    """Load ``<name>.zip`` and, if present, ``<name>_vecnormalize.pkl`` beside it."""
    checkpoint = Path(checkpoint)
    model = ALGOS[algo].load(checkpoint, device=device)
    stats = checkpoint.with_name(f"{checkpoint.stem}_vecnormalize.pkl")
    if not stats.exists():
        return model, None
    with stats.open("rb") as file:  # our own training output; never load untrusted pickles
        normalizer = pickle.load(file)
    normalizer.training = False
    return model, normalizer.normalize_obs
