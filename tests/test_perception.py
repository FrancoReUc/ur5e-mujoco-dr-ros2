import inspect
from pathlib import Path

import numpy as np
import pytest

from ur5e_mujoco import UR5ePickPlaceEnv, perception
from ur5e_mujoco.env import CUBE_HALF
from ur5e_mujoco.perception import (CAMERA, CUBE_EE, CUBE_POS, CUBE_QUAT, CUBE_VEL, EE, GOAL, GOAL_CUBE,
                                    Camera, CubeTracker, RGBDObservationWrapper, red_mask)
from ur5e_mujoco.scripted import ScriptedPolicy

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CUBE_SLOTS = np.r_[CUBE_POS, CUBE_QUAT, CUBE_VEL, CUBE_EE, GOAL_CUBE]


def make(name="baseline", **kwargs):
    return RGBDObservationWrapper(UR5ePickPlaceEnv(CONFIGS / f"{name}.yaml"), **kwargs)


def cube_position(env):
    base = env.unwrapped
    return base.data.xpos[base._cube_body].copy()


def test_project_backproject_roundtrip():
    env = make()
    env.reset(seed=0)
    camera = env.camera
    assert camera.fx == camera.fy == pytest.approx(240 / np.tan(np.deg2rad(22.5)))
    np.testing.assert_allclose(camera.R @ camera.R.T, np.eye(3), atol=1e-9)
    point = np.array([0.47, -0.1, 0.44])
    u, v = camera.project(point)[0]
    depth = -((point - camera.t) @ camera.R)[2]
    np.testing.assert_allclose(camera.backproject(u - 0.5, v - 0.5, depth), point, atol=1e-9)
    env.close()


def test_backprojection_matches_rendered_depth():
    """A pixel at the image of the cube's front face back-projects onto that face."""
    env = UR5ePickPlaceEnv(CONFIGS / "baseline.yaml")
    env.cfg.poses.randomize = False
    env.reset(seed=0)
    camera = Camera.from_mujoco(env.model, env.data, CAMERA, 480, 640)
    face = env.data.xpos[env._cube_body] + [CUBE_HALF, 0.0, 0.0]
    u, v = np.floor(camera.project(face)[0]).astype(int)
    depth = env.render_camera(CAMERA, 480, 640, depth=True)
    point = camera.backproject(u, v, depth[v, u])
    assert np.linalg.norm(point - face) < 0.003
    env.close()


@pytest.mark.parametrize("name,limit", [("baseline", 0.005), ("dr", 0.010)])
def test_localization_accuracy_across_random_poses(name, limit):
    env = make(name)
    errors = []
    for seed in range(20):
        env.reset(seed=seed)
        assert env.tracker.detection is not None
        errors.append(np.linalg.norm(env.tracker.detection.position - cube_position(env)))
    env.close()
    assert np.median(errors) < limit
    assert max(errors) < 0.010


def test_estimator_has_no_route_to_ground_truth():
    """The estimator code never mentions simulator state; it only gets images and proprioception."""
    for obj in (perception.detect_cube, perception.fit_box, perception.red_mask, CubeTracker):
        source = inspect.getsource(obj)
        for forbidden in ("xpos", "qpos", "qvel", "env.", "data.", "_cube_", "is_grasped", "contact"):
            assert forbidden not in source, f"{obj.__name__} uses {forbidden}"
    source = inspect.getsource(RGBDObservationWrapper)
    for forbidden in ("xpos", "qpos", "qvel", "_cube_body", "is_grasped", "info["):
        assert forbidden not in source


def test_output_ignores_ground_truth_cube_slots(monkeypatch):
    """Scrambling every ground-truth cube slot of the inner observation changes nothing."""
    def rollout(scramble):
        env = make("dr")
        if scramble:
            original = env.unwrapped._state_obs
            rng = np.random.default_rng(1)

            def scrambled():
                obs = original()
                obs[CUBE_SLOTS] = rng.normal(0, 10, len(CUBE_SLOTS))
                return obs

            monkeypatch.setattr(env.unwrapped, "_state_obs", scrambled)
        clean = UR5ePickPlaceEnv(CONFIGS / "dr.yaml")  # drives both runs with identical actions
        clean.reset(seed=3)
        policy = ScriptedPolicy(clean)
        out = [env.reset(seed=3)[0]]
        for _ in range(40):
            action = policy()
            clean.step(action)
            out.append(env.step(action)[0])
        env.close()
        clean.close()
        return np.array(out)

    np.testing.assert_array_equal(rollout(False), rollout(True))


def test_wrapper_slots_are_consistent_and_proprioception_untouched():
    env, plain = make("dr"), UR5ePickPlaceEnv(CONFIGS / "dr.yaml")
    obs, truth = env.reset(seed=4)[0], plain.reset(seed=4)[0]
    other = np.setdiff1d(np.arange(40), CUBE_SLOTS)
    np.testing.assert_array_equal(obs[other], truth[other])  # same noise stream as privileged
    np.testing.assert_allclose(obs[CUBE_EE], obs[CUBE_POS] - obs[EE], atol=1e-6)
    np.testing.assert_allclose(obs[GOAL_CUBE], obs[GOAL] - obs[CUBE_POS], atol=1e-6)
    np.testing.assert_array_equal(obs[CUBE_VEL], 0.0)
    env.close()
    plain.close()


def test_hidden_cube_keeps_last_estimate():
    env = make()
    env.reset(seed=2)
    tracker, before = env.tracker, env.tracker.position.copy()
    blank = np.zeros_like(env.rgb)
    for _ in range(5):
        position, _ = tracker.update(blank, env.depth, env.camera, np.array([0.45, 0.0, 0.6]), 0.0, 1.0, -1.0)
        assert tracker.detection is None
        np.testing.assert_array_equal(position, before)
    env.close()


def test_held_cube_follows_end_effector_while_hidden():
    env = make()
    env.reset(seed=2)
    tracker, start = env.tracker, env.tracker.position.copy()
    blank = np.zeros_like(env.rgb)
    args = (env.depth, env.camera)
    for _ in range(2):  # fingers commanded shut and stalled on an object at the estimate
        tracker.update(blank, *args, start, 0.0, 0.44, 1.0)
    assert tracker.held
    path = [start + [0.005 * i, 0.004 * i, 0.003 * i] for i in range(20)]
    for ee in path:
        position, _ = tracker.update(blank, *args, ee, 0.0, 0.44, 1.0)
        np.testing.assert_allclose(position, ee, atol=1e-9)
    released, _ = tracker.update(blank, *args, path[-1] + [0.0, 0.0, 0.1], 0.0, 0.9, -1.0)
    assert not tracker.held
    np.testing.assert_allclose(released, path[-1], atol=1e-9)
    env.close()


def test_closed_loop_grasp_tracking():
    """Scripted pick-and-place: the estimate stays close while the gripper hides the cube."""
    env = make()
    env.reset(seed=1)
    policy, errors, held = ScriptedPolicy(env.unwrapped), [], 0
    for _ in range(150):
        *_, info = env.step(policy())
        errors.append(np.linalg.norm(env.tracker.position - cube_position(env)))
        held += env.tracker.held
    env.close()
    assert held > 10
    assert np.percentile(errors, 95) < 0.02


def test_red_mask_ignores_table_and_goal_colours():
    rgb = np.array([[[217, 31, 26], [184, 143, 97], [26, 191, 64], [60, 8, 6]]], np.uint8)
    np.testing.assert_array_equal(red_mask(rgb), [[True, False, False, True]])
