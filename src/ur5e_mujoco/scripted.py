"""Privileged scripted pick-and-place, used to check that the task is solvable."""

import numpy as np

from .env import CUBE_HALF, POS_STEP, TABLE_Z, YAW_STEP, UR5ePickPlaceEnv


class ScriptedPolicy:
    """Waypoint controller reading ground truth from the simulator."""

    def __init__(self, env: UR5ePickPlaceEnv):
        self.env = env
        self.phase = 0
        self.timer = 0

    def __call__(self) -> np.ndarray:
        env = self.env
        cube = env.data.xpos[env.model.body("cube").id]
        goal = env.data.mocap_pos[env.model.body("goal").mocapid[0]]
        rot = env.data.xmat[env.model.body("cube").id].reshape(3, 3)
        cube_yaw = np.arctan2(rot[1, 0], rot[0, 0])
        yaw = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4  # nearest face

        grasp_z = TABLE_Z + CUBE_HALF
        high = TABLE_Z + 0.18
        # (target position, gripper command, steps to dwell once there)
        phases = [
            ([cube[0], cube[1], high], -1.0, 0),
            ([cube[0], cube[1], grasp_z], -1.0, 4),
            ([cube[0], cube[1], grasp_z], 1.0, 12),
            ([env._target_pos[0], env._target_pos[1], high], 1.0, 0),
            ([goal[0], goal[1], high], 1.0, 4),
            ([goal[0], goal[1], grasp_z + 0.003], 1.0, 6),
            ([goal[0], goal[1], grasp_z + 0.003], -1.0, 10),
            ([goal[0], goal[1], high], -1.0, 1000),
        ]
        target, grip, dwell = phases[self.phase]
        error = np.asarray(target) - env._target_pos
        yaw_error = yaw - env._target_yaw if self.phase < 3 else 0.0
        action = np.array([*(error / POS_STEP), yaw_error / YAW_STEP, grip])

        settled = np.linalg.norm(error) < 0.004
        self.timer = self.timer + 1 if settled else 0
        if settled and self.timer > dwell and self.phase < len(phases) - 1:
            self.phase += 1
            self.timer = 0
        return np.clip(action, -1.0, 1.0).astype(np.float32)
