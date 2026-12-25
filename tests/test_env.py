from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from ur5e_mujoco import EnvConfig, UR5ePickPlaceEnv, load_config
from ur5e_mujoco.scripted import ScriptedPolicy

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def make_env():
    envs = []

    def _make(name="baseline", images=False):
        cfg = load_config(CONFIGS / f"{name}.yaml")
        cfg.use_rgb = cfg.use_depth = images
        envs.append(UR5ePickPlaceEnv(cfg))
        return envs[-1]

    yield _make
    for env in envs:
        env.close()


@pytest.mark.parametrize("name", ["baseline", "dr"])
def test_gymnasium_api(make_env, name):
    check_env(make_env(name), skip_render_check=True)


def test_reset_step_and_spaces(make_env):
    env = make_env()
    obs, info = env.reset(seed=0)
    assert env.action_space.shape == (5,)
    assert obs.shape == (env.STATE_DIM,)
    assert env.observation_space.contains(obs)
    assert info["is_success"] is False
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert not terminated and not truncated
    assert "is_success" in info


def test_truncates_at_episode_limit(make_env):
    env = make_env()
    env.cfg.max_episode_steps = 3
    env.reset(seed=0)
    flags = [env.step(np.zeros(5))[3] for _ in range(3)]
    assert flags == [False, False, True]


@pytest.mark.parametrize("name", ["baseline", "dr"])
def test_rgb_depth_shapes(make_env, name):
    env = make_env(name, images=True)
    obs, _ = env.reset(seed=0)
    assert obs["rgb"].shape == (128, 128, 3) and obs["rgb"].dtype == np.uint8
    assert obs["depth"].shape == (128, 128, 1) and obs["depth"].dtype == np.float32
    assert env.observation_space.contains(obs)
    assert obs["rgb"].std() > 10
    assert 0.5 < np.median(obs["depth"]) < 1.5


def test_baseline_is_fixed(make_env):
    env = make_env("baseline")
    a, _ = env.reset(seed=1)
    params = env.episode_params
    b, _ = env.reset(seed=2)
    assert np.allclose(a, b)
    assert params["cube_mass"] == env.episode_params["cube_mass"] == pytest.approx(0.1)


def test_dr_changes_parameters_within_ranges(make_env):
    env = make_env("dr")
    samples = []
    for seed in range(8):
        env.reset(seed=seed)
        samples.append(env.episode_params)
    for key in ("surface_friction", "pad_friction", "cube_mass", "cube_xy", "goal_xy", "cube_yaw"):
        assert np.all(np.ptp(np.array([s[key] for s in samples]), axis=0) > 0), key
    lo, hi = env.cfg.dr.cube_mass_scale
    assert all(0.1 * lo <= s["cube_mass"] <= 0.1 * hi for s in samples)


def test_dr_does_not_accumulate_and_is_seeded(make_env):
    env = make_env("dr")
    first, _ = env.reset(seed=3)
    mass = env.episode_params["cube_mass"]
    for _ in range(20):
        env.reset()
    again, _ = env.reset(seed=3)
    assert env.episode_params["cube_mass"] == pytest.approx(mass)
    assert np.allclose(first, again)


def test_observation_noise(make_env):
    env = make_env("dr")
    env.reset(seed=0)
    assert not np.allclose(env._state_obs(), env._state_obs())


def test_perturbation_applies_force_and_moves_cube(make_env):
    env = make_env("baseline")
    env.cfg.perturbation.enabled = True
    env.cfg.perturbation.start_step = (2, 2)
    env.cfg.perturbation.duration_steps = (4, 4)
    env.cfg.perturbation.cube_force = (2.0, 2.0)
    env.reset(seed=0)
    cube = env.model.body("cube").id
    start = env.data.xpos[cube].copy()
    active = []
    for _ in range(10):
        info = env.step(np.zeros(5))[4]
        active.append(info["perturbation_active"])
        force = np.linalg.norm(env.data.xfrc_applied[cube, :3])
        assert force == pytest.approx(2.0 if info["perturbation_active"] else 0.0)
    assert active == [False] * 2 + [True] * 4 + [False] * 4
    assert np.linalg.norm(env.data.xpos[cube] - start) > 0.01


def test_no_perturbation_in_baseline(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    for _ in range(20):
        assert not env.step(np.zeros(5))[4]["perturbation_active"]
        assert not env.data.xfrc_applied.any()


def test_scripted_policy_succeeds(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    policy = ScriptedPolicy(env)
    stages = set()
    for _ in range(env.cfg.max_episode_steps):
        _, reward, _, _, info = env.step(policy())
        stages.update(k for k in ("is_grasped", "has_lifted", "is_placed") if info[k])
    assert stages == {"is_grasped", "has_lifted", "is_placed"}
    assert info["is_success"]
    assert reward > 9.0


def test_unknown_config_key_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("dr:\n  enabld: true\n")
    with pytest.raises(ValueError):
        load_config(path)
    assert not EnvConfig().dr.enabled
