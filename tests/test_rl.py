import multiprocessing
from pathlib import Path

import numpy as np
import pytest

from ur5e_mujoco.rl import METRICS, evaluate, evaluate_chunked, make_vec_env

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class Idle:
    def predict(self, obs, deterministic):
        assert deterministic
        return np.zeros((len(obs), 5), np.float32), None


def test_evaluate_reports_metrics_and_is_repeatable():
    venv = make_vec_env(CONFIGS / "dr.yaml", 2, subproc=False)
    first, second = evaluate(Idle(), venv, seed=5), evaluate(Idle(), venv, seed=5)
    venv.close()
    assert set(first) == set(METRICS)
    assert first == second
    assert first["success_rate"] == first["lift_rate"] == 0.0
    assert first["mean_ep_len"] == 200


def test_chunked_evaluation_stays_in_one_process_and_matches_batched():
    venv = make_vec_env(CONFIGS / "dr.yaml", 3, subproc=False)
    batched = evaluate(Idle(), venv, seed=5)
    venv.close()
    before = len(multiprocessing.active_children())
    chunked = evaluate_chunked(Idle(), CONFIGS / "dr.yaml", seed=5, episodes=3)
    assert len(multiprocessing.active_children()) == before
    assert chunked == pytest.approx(batched)
