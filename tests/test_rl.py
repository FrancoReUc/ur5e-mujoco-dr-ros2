from pathlib import Path

import numpy as np

from ur5e_mujoco.rl import METRICS, evaluate, make_vec_env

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
