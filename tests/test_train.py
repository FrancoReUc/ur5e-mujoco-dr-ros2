import importlib.util
import multiprocessing
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from ur5e_mujoco import rl

ROOT = Path(__file__).resolve().parents[1]


class Idle:
    def predict(self, obs, deterministic):
        return np.zeros((len(obs), 5), np.float32), None


def load_train():
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("extra,sizes", [([], [1, 1, 1]), (["--eval-n-envs", "2"], [2, 1])])
def test_in_training_eval_runs_in_one_process(monkeypatch, extra, sizes):
    train = load_train()
    args = train.build_parser().parse_args(
        ["--config", str(ROOT / "configs" / "baseline.yaml"), "--timesteps", "1", "--run-name", "unused",
         "--eval-episodes", "3", *extra])
    seen = []

    def fake_evaluate(model, venv, seed, normalize=None):
        seen.append((type(venv), venv.num_envs, seed))
        return dict.fromkeys(rl.METRICS, 0.0)

    monkeypatch.setattr(rl, "evaluate", fake_evaluate)
    before = len(multiprocessing.active_children())
    train.run_eval(Idle(), args, None)
    assert len(multiprocessing.active_children()) == before
    assert [kind for kind, _, _ in seen] == [DummyVecEnv] * len(sizes)
    assert [n for _, n, _ in seen] == sizes
    # chunk starts keep episode i on eval_seed + i
    assert [seed for *_, seed in seen] == [args.eval_seed + sum(sizes[:i]) for i in range(len(sizes))]
