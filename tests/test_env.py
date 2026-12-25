from pathlib import Path

import mujoco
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


def test_both_configs_share_pose_distribution():
    baseline, dr = (load_config(CONFIGS / f"{n}.yaml") for n in ("baseline", "dr"))
    assert baseline.poses == dr.poses
    assert baseline.poses.randomize
    assert baseline.poses.cube_x == (0.38, 0.55)
    assert baseline.poses.cube_y == (-0.22, -0.02)
    assert baseline.poses.cube_yaw == (-0.7854, 0.7854)
    assert baseline.poses.goal_x == (0.38, 0.55)
    assert baseline.poses.goal_y == (0.06, 0.24)
    assert (baseline.nominal_cube_pos, baseline.frame_skip, baseline.max_episode_steps) == (
        dr.nominal_cube_pos, dr.frame_skip, dr.max_episode_steps)
    assert not baseline.dr.enabled and not baseline.perturbation.enabled
    assert dr.dr.enabled and dr.perturbation.enabled


def test_same_seed_gives_same_layout_in_both_configs(make_env):
    baseline, dr = make_env("baseline"), make_env("dr")
    layouts = []
    for seed in range(20):
        baseline.reset(seed=seed)
        dr.reset(seed=seed)
        for key in ("cube_xy", "cube_yaw", "goal_xy"):
            assert np.allclose(baseline.episode_params[key], dr.episode_params[key]), key
        layouts.append([*baseline.episode_params["cube_xy"], *baseline.episode_params["goal_xy"]])
    assert np.all(np.ptp(layouts, axis=0) > 0.08)


def test_baseline_applies_no_physics_dr_noise_or_pushes(make_env):
    env = make_env("baseline")
    for seed in range(5):
        env.reset(seed=seed)
        np.testing.assert_array_equal(env.model.geom_friction, env._nominal_friction)
        np.testing.assert_array_equal(env.model.body_mass, env._nominal_mass)
        assert np.array_equal(env._state_obs(), env._state_obs())
        assert not env._pulses


@pytest.mark.parametrize("name", ["baseline", "dr"])
def test_compiled_impratio(make_env, name):
    assert make_env(name).model.opt.impratio == 10.0


def _cube_pixels(env, camera):
    renderer = mujoco.Renderer(env.model, 128, 128)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(env.data, camera=camera)
    ids = renderer.render()[..., 0].copy()
    renderer.close()
    return int(np.sum(ids == env.model.geom("cube_geom").id))


def test_front_camera_renders_and_sees_cube_before_grasp(make_env):
    env = make_env("baseline", images=True)
    env.cfg.camera = "front_rgbd"
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        assert obs["rgb"].shape == (128, 128, 3) and obs["rgb"].std() > 10
        assert 0.3 < np.median(obs["depth"]) < 2.0
        visible_at_reset = _cube_pixels(env, "front_rgbd")
        policy = ScriptedPolicy(env)
        while policy.phase < 2:  # stop with open fingers around the cube
            env.step(policy())
        assert visible_at_reset > 20
        assert _cube_pixels(env, "front_rgbd") > 0.5 * visible_at_reset, seed


@pytest.mark.parametrize("grip", [0.2, 0.5])
def test_pressing_on_top_of_cube_is_not_a_grasp(make_env, grip):
    env = make_env("baseline")
    env.reset(seed=0)
    cube = env.data.xpos[env.model.body("cube").id].copy()
    touched = False
    for step in range(80):
        target = np.array([cube[0], cube[1], 0.45 if step < 30 else 0.40])
        _, reward, _, _, info = env.step(np.array([*((target - env._target_pos) / 0.02), 0.0, grip]))
        assert reward <= 1.0  # never more than the reach stage
        touched |= all(env._pad_contacts())
        assert not info["is_grasped"]
    assert touched  # both pads did reach the cube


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


@pytest.mark.parametrize("name,required", [("baseline", 10), ("dr", 6)])
def test_scripted_policy_succeeds(make_env, name, required):
    env = make_env(name)
    solved = 0
    for seed in range(10):
        env.reset(seed=seed)
        policy = ScriptedPolicy(env)
        stages = set()
        for _ in range(env.cfg.max_episode_steps):
            info = env.step(policy())[4]
            stages.update(k for k in ("is_grasped", "has_lifted", "is_placed") if info[k])
        if info["is_success"]:
            assert stages == {"is_grasped", "has_lifted", "is_placed"}
            solved += 1
    print(f"scripted oracle, {name}: {solved}/10")
    assert solved >= required


def test_reward_stages_are_strictly_ordered(make_env):
    """Each later stage pays more per step, so stalling early is never optimal."""
    env = make_env("baseline")
    env.reset(seed=0)
    policy = ScriptedPolicy(env)
    stages = {"reach": [], "grasp": [], "carry": [], "placed": [], "success": []}
    for _ in range(env.cfg.max_episode_steps):
        _, reward, _, _, info = env.step(policy())
        if info["is_success"]:
            stage = "success"
        elif info["has_lifted"] and info["is_placed"]:
            stage = "placed"
        elif info["is_grasped"]:
            stage = "carry" if info["has_lifted"] else "grasp"
        elif not info["has_lifted"]:
            stage = "reach"
        else:
            continue
        stages[stage].append(reward)
    bounds = [(min(r), max(r)) for r in stages.values()]
    assert all(low_next > high for (_, high), (low_next, _) in zip(bounds, bounds[1:])), bounds


def test_unknown_config_key_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("dr:\n  enabld: true\n")
    with pytest.raises(ValueError):
        load_config(path)
    assert not EnvConfig().dr.enabled
