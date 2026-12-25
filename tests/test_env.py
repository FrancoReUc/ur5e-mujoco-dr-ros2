from pathlib import Path

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from ur5e_mujoco import EnvConfig, UR5ePickPlaceEnv, load_config
from ur5e_mujoco.env import (CUBE_HALF, GOAL_TOLERANCE, LOWER_RADIUS, PLACED_BASE, SUCCESS_REWARD, TABLE_Z,
                             WORKSPACE_HIGH, WORKSPACE_LOW)
from ur5e_mujoco.rl import curriculum_level, make_vec_env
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


def _oracle_rollout(env, seed, release=True):
    """Rewards and infos of the scripted policy; ``release=False`` keeps the gripper shut."""
    env.reset(seed=seed)
    policy, closed, rewards, infos = ScriptedPolicy(env), False, [], []
    for _ in range(env.cfg.max_episode_steps):
        if not release:
            policy.phase = min(policy.phase, 5)  # stay down on the goal, never retreat
        action = policy()
        closed |= action[4] > 0
        if closed and not release:
            action[4] = 1.0
        _, reward, _, _, info = env.step(action)
        rewards.append(reward)
        infos.append(info)
    return np.array(rewards), infos


def test_release_dominates_holding(make_env):
    env = make_env("baseline")
    discount = 0.99 ** np.arange(200)
    for seed in range(3):
        released, infos = _oracle_rollout(env, seed)
        held, held_infos = _oracle_rollout(env, seed, release=False)
        assert infos[-1]["is_success"] and not held_infos[-1]["is_success"]
        assert held_infos[-1]["is_grasped"] and held_infos[-1]["is_placed"]
        assert held.max() <= PLACED_BASE
        print(f"discounted released {discount @ released:.1f} held {discount @ held:.1f}")
        assert discount @ released > 1.2 * (discount @ held)
    # Even the best non-success state, repeated forever, is worth less than success
    info = {"is_success": False, "has_lifted": True, "is_placed": True}
    assert env._reward(info, np.array([0, 0, 0, 0, -1.0])) <= PLACED_BASE + 1.0 < SUCCESS_REWARD


def test_open_command_is_rewarded_only_low_over_goal(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    closed, opened = np.array([0, 0, 0, 0, 1.0]), np.array([0, 0, 0, 0, -1.0])
    carry = {"is_success": False, "has_lifted": True, "is_placed": False, "is_grasped": True,
             "goal_distance": 0.01, "cube_height": 0.015}
    placed = {**carry, "is_placed": True, "cube_height": 0.0}
    for info in (carry, placed):
        half = env._reward(info, np.zeros(5))
        assert env._reward(info, closed) < half < env._reward(info, opened)
    for info in ({**carry, "goal_distance": 0.2}, {**carry, "cube_height": 0.1}):
        assert env._reward(info, opened) == env._reward(info, closed)


def test_dropping_away_from_goal_pays_less_than_reach(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    policy = ScriptedPolicy(env)
    while policy.phase < 4:  # lifted, still over the pick-up spot
        env.step(policy())
    for _ in range(15):
        _, reward, _, _, info = env.step(np.array([0, 0, 0, 0, -1.0]))
    assert info["has_lifted"] and not info["is_grasped"] and not info["is_placed"]
    assert reward <= 1.0


def test_dr_curriculum_scales_physics_noise_and_pushes(make_env):
    env = make_env("dr")
    samples = {}
    for level in (0.0, 0.5, 1.0):
        env.set_dr_level(level)
        env.reset(seed=4)
        noise = env._noise(1.0, 2000)
        samples[level] = (env.episode_params, [p[3] for p in env._pulses], noise.std())
    nominal = {"surface_friction": env._nominal_friction[env._cube_geom, 0],
               "pad_friction": env._nominal_friction[min(env._pads["left"]), 0],
               "cube_mass": env._nominal_mass[env._cube_body]}
    (zero, zero_push, zero_std), (half, half_push, half_std), (full, full_push, full_std) = samples.values()
    for key, value in nominal.items():
        assert zero[key] == pytest.approx(value)
        assert full[key] != pytest.approx(value)
        assert half[key] == pytest.approx((value + full[key]) / 2)
    assert zero_std == 0 and half_std == pytest.approx(0.5, rel=0.1) and full_std == pytest.approx(1.0, rel=0.1)
    for z, h, f in zip(zero_push, half_push, full_push):
        assert not z.any() and np.linalg.norm(f) > 0
        np.testing.assert_allclose(h, f / 2)
    for key in ("cube_xy", "cube_yaw", "goal_xy"):
        assert np.allclose(zero[key], full[key]), key


def test_curriculum_schedule_and_full_dr_by_default(make_env):
    assert make_env("dr").dr_level == 1.0  # evaluation envs are never scaled
    assert [curriculum_level(t, 1000, 0.4) for t in (0, 200, 400, 900)] == [0.0, 0.5, 1.0, 1.0]
    assert curriculum_level(0, 1000, 0.0) == 1.0
    venv = make_vec_env(CONFIGS / "dr.yaml", 2, subproc=False)
    venv.env_method("set_dr_level", 0.25)
    assert venv.get_attr("dr_level") == [0.25, 0.25]
    venv.close()


def _carry_reward(env, d_xy, height=0.1, cmd=1.0):
    """Reward of holding the lifted cube ``d_xy`` metres short of the goal."""
    goal = env.data.mocap_pos[env.model.body("goal").mocapid[0]]
    env.data.xpos[env.model.body("cube").id] = [goal[0], goal[1] - d_xy, TABLE_Z + CUBE_HALF + height]
    info = {"is_success": False, "has_lifted": True, "is_grasped": True,
            "is_placed": d_xy < GOAL_TOLERANCE and height < 0.01, "goal_distance": d_xy, "cube_height": height}
    return env._reward(info, np.array([1.0, 1.0, 1.0, 1.0, cmd]) if d_xy > 0.6 else np.array([0, 0, 0, 0, cmd]))


def test_carry_reward_has_strong_gradient_toward_goal(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    rewards = [_carry_reward(env, d) for d in np.linspace(0.62, 0.0, 63)]
    assert np.all(np.diff(rewards) > 0)
    # over 3 reward per metre at 30 cm; closing that gap is worth about 2 per step, more once lowered
    assert (_carry_reward(env, 0.29) - _carry_reward(env, 0.31)) / 0.02 > 3.0
    assert _carry_reward(env, 0.0) - _carry_reward(env, 0.30) > 1.9
    assert _carry_reward(env, 0.0, height=0.01) - _carry_reward(env, 0.30, height=0.2) > 2.5
    # lowering over the goal pays; hoisting far above the table costs
    assert _carry_reward(env, 0.0, 0.01) > _carry_reward(env, 0.0, 0.1) > _carry_reward(env, 0.0, 0.16)
    assert _carry_reward(env, 0.3, 0.15) > _carry_reward(env, 0.3, 0.3)


def test_carry_sits_between_grasp_and_placed(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    env.data.mocap_pos[env.model.body("goal").mocapid[0]] = [0.38, 0.24, TABLE_Z + 0.001]
    action = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    worst_d = np.hypot(WORKSPACE_HIGH[0] - 0.38, WORKSPACE_LOW[1] - 0.24)  # farthest corner
    info = {"is_success": False, "has_lifted": True, "is_grasped": True, "is_placed": False,
            "goal_distance": worst_d, "cube_height": 0.33}
    env.data.xpos[env.model.body("cube").id] = [WORKSPACE_HIGH[0], WORKSPACE_LOW[1], TABLE_Z + 0.35]
    grasp_max = env._reward({**info, "has_lifted": False, "cube_height": 0.08}, np.zeros(5))
    assert env._reward(info, action) > grasp_max == pytest.approx(3.0)

    carry = [_carry_reward(env, d, h, cmd) for d in (0.0, 0.02, 0.049, 0.05, 0.1)
             for h in (0.0, 0.01, 0.02, 0.05, 0.125) for cmd in (-1.0, 1.0) if not (d < 0.05 and h < 0.01)]
    placed = _carry_reward(env, 0.0, 0.0, cmd=1.0)
    assert max(carry) < placed < SUCCESS_REWARD


def test_lowering_over_goal_is_a_strong_reward_jump(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    for d in (0.0, 0.03, 0.049):
        hover, low = _carry_reward(env, d, 0.13), _carry_reward(env, d, 0.02)
        assert low - hover > 2.0, (d, hover, low)
        heights = [_carry_reward(env, d, h) for h in np.linspace(0.15, 0.01, 29)]
        assert np.all(np.diff(heights) > 0)
    # no lowering bonus away from the goal: the same small slope with or without it
    far = LOWER_RADIUS + 0.01
    assert _carry_reward(env, far, 0.02) - _carry_reward(env, far, 0.13) < 1.0
    # lowering short of the goal never beats hovering over it and then lowering
    assert _carry_reward(env, 0.0, 0.02) > _carry_reward(env, 0.1, 0.02) + 2.0


def test_discounted_return_prefers_release_to_every_stall(make_env):
    env = make_env("baseline")
    env.reset(seed=0)
    discount = 0.99 ** np.arange(200)

    def scripted(seed, stop_phase=None, open_after=None):
        env.reset(seed=seed)
        policy, rewards = ScriptedPolicy(env), []
        for _ in range(200):
            if stop_phase is not None:
                policy.phase = min(policy.phase, stop_phase)
            action = policy()
            if open_after is not None and policy.phase >= open_after:
                action = np.array([0, 0, 0, 0, -1.0])
            rewards.append(env.step(action)[1])
        return float(discount @ np.array(rewards))

    for seed in range(3):
        release = scripted(seed)
        stalls = {"hover_over_goal": scripted(seed, stop_phase=4), "never_lift": scripted(seed, stop_phase=2),
                  "hold_at_pickup": scripted(seed, stop_phase=3), "drop_at_pickup": scripted(seed, open_after=4)}
        print(f"seed {seed}: release {release:.0f} " + " ".join(f"{k} {v:.0f}" for k, v in stalls.items()))
        assert release > 1.25 * max(stalls.values())
