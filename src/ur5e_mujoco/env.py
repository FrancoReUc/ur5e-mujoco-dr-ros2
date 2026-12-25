"""Gymnasium pick-and-place environment for a UR5e with a Robotiq 2F-85 gripper."""

from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .dr_config import EnvConfig, load_config

SCENE_XML = Path(__file__).with_name("scene.xml")
TABLE_Z = 0.4
CUBE_HALF = 0.02

ARM_JOINTS = [
    f"robot_{n}_joint"
    for n in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
]
ARM_ACTUATORS = [
    f"robot_{n}" for n in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
]
GRIPPER_ACTUATOR = "robot_gripper_fingers_actuator"
PINCH_SITE = "robot_gripper_pinch"
PAD_GEOMS = {side: [f"robot_gripper_{side}_pad{i}" for i in (1, 2)] for side in ("left", "right")}

# IK seed: elbow-up posture with the tool pointing down
IK_SEED = np.array([3.14, -1.57, 1.57, -1.57, -1.57, 0.0])
HOME_POS = np.array([0.45, 0.0, TABLE_Z + 0.20])
WORKSPACE_LOW = np.array([0.28, -0.32, TABLE_Z + 0.012])
WORKSPACE_HIGH = np.array([0.65, 0.32, TABLE_Z + 0.35])
YAW_LIMIT = np.pi / 2

POS_STEP = 0.02  # m per control step at |action| = 1
YAW_STEP = 0.15  # rad per control step at |action| = 1
LIFT_HEIGHT = 0.08  # m above the resting height
GOAL_TOLERANCE = 0.05  # m, horizontal
RELEASE_HEIGHT = 0.06  # m, below this an open command over the goal is rewarded
RELEASE_WEIGHT = 1.0
LOWER_WEIGHT = 2.2  # pays for descending onto the goal
LOWER_FULL_RADIUS = GOAL_TOLERANCE  # m, horizontal: full lowering reward inside this
LOWER_RADIUS = 0.08  # m, horizontal: none outside this
GRASP_OPENING = 0.5  # gripper opening fraction that still touches the cube
CARRY_BASE = 2.85  # smallest round offset keeping the worst carry state above grasp/lift (3.0)
CARRY_MAX_HEIGHT = 0.18  # m, cube height above rest beyond which carrying is penalized
PLACED_BASE = 10.5  # above the best carry state (< 10.5)
SUCCESS_REWARD = 15.0  # ~1.4x holding the cube shut on the goal


class UR5ePickPlaceEnv(gym.Env):
    """Pick up a cube and place it in the goal zone.

    Action (5,), each in [-1, 1]: end-effector ``dx, dy, dz, dyaw`` and gripper
    command (-1 open, +1 closed). The tool is kept pointing down and the Cartesian
    target is tracked with damped least-squares IK driving the joint servos.

    Observation: a float32 state vector (see ``_state_obs``). With ``use_rgb`` or
    ``use_depth`` it is a dict with keys ``state``, ``rgb`` and ``depth``.
    Depth is in metres; 0 marks a dropped pixel.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}
    STATE_DIM = 40

    def __init__(self, config: EnvConfig | str | Path | None = None, render_mode: str | None = None):
        if isinstance(config, (str, Path)):
            config = load_config(config)
        self.cfg = deepcopy(config) if config is not None else EnvConfig()
        self.render_mode = render_mode

        spec = mujoco.MjSpec.from_file(str(SCENE_XML))
        for body in spec.bodies:  # real UR controllers compensate gravity
            if body.name.startswith("robot_"):
                body.gravcomp = 1.0
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._cache_ids()

        # Nominal values that randomization scales from
        self._nominal_friction = self.model.geom_friction.copy()
        self._nominal_mass = self.model.body_mass.copy()
        self._nominal_inertia = self.model.body_inertia.copy()

        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)
        state_space = spaces.Box(-np.inf, np.inf, (self.STATE_DIM,), np.float32)
        if self.cfg.use_rgb or self.cfg.use_depth:
            h, w = self.cfg.image_height, self.cfg.image_width
            obs = {"state": state_space}
            if self.cfg.use_rgb:
                obs["rgb"] = spaces.Box(0, 255, (h, w, 3), np.uint8)
            if self.cfg.use_depth:
                obs["depth"] = spaces.Box(0.0, np.inf, (h, w, 1), np.float32)
            self.observation_space = spaces.Dict(obs)
        else:
            self.observation_space = state_space

        self.episode_params: dict = {}
        self.dr_level = 1.0  # curriculum strength of DR and pushes; training lowers it
        self._reset_state()

    # ------------------------------------------------------------------ setup
    def _cache_ids(self) -> None:
        m = self.model
        joints = [m.joint(n) for n in ARM_JOINTS]
        self._qpos_adr = np.array([j.qposadr[0] for j in joints])
        self._dof_adr = np.array([j.dofadr[0] for j in joints])
        self._joint_range = np.array([j.range for j in joints])
        self._arm_act = np.array([m.actuator(n).id for n in ARM_ACTUATORS])
        self._grip_act = m.actuator(GRIPPER_ACTUATOR).id
        self._site = m.site(PINCH_SITE).id
        self._cube_body = m.body("cube").id
        self._cube_geom = m.geom("cube_geom").id
        self._cube_qpos = m.joint("cube_joint").qposadr[0]
        self._cube_dof = m.joint("cube_joint").dofadr[0]
        self._goal_mocap = m.body("goal").mocapid[0]
        self._arm_body = m.body(self.cfg.perturbation.arm_body).id
        self._table_geom = m.geom("table_top").id
        self._pads = {s: {m.geom(n).id for n in names} for s, names in PAD_GEOMS.items()}
        self._drivers = [m.joint(f"robot_gripper_{s}_driver_joint").qposadr[0] for s in ("left", "right")]

    def _reset_state(self) -> None:
        self._step_count = 0
        self._has_lifted = False
        self._target_pos = HOME_POS.copy()
        self._target_yaw = 0.0
        self._q_target = IK_SEED.copy()
        self._grip_cmd = -1.0
        self._pulses: list[tuple[int, int, int, np.ndarray]] = []

    # ---------------------------------------------------------- randomization
    def set_dr_level(self, level: float) -> None:
        """Curriculum strength in [0, 1]: scales DR ranges, sensor noise and push forces.

        Physics and pushes change from the next reset, sensor noise at once.
        Poses are never scaled.
        """
        self.dr_level = float(np.clip(level, 0.0, 1.0))

    def _uniform(self, bounds) -> float:
        return float(self.np_random.uniform(*bounds))

    def _scale(self, bounds) -> float:
        """A DR multiplier, shrunk toward 1 by the curriculum level."""
        value = self._uniform(bounds)
        return value if self.dr_level == 1.0 else 1.0 + self.dr_level * (value - 1.0)

    def _randomize(self) -> None:
        m, dr, poses = self.model, self.cfg.dr, self.cfg.poses
        m.geom_friction[:] = self._nominal_friction
        m.body_mass[:] = self._nominal_mass
        m.body_inertia[:] = self._nominal_inertia

        surface = pad = mass = 1.0
        yaw = 0.0
        cube_xy = np.array(self.cfg.nominal_cube_pos, dtype=float)
        goal_xy = np.array(self.cfg.nominal_goal_pos, dtype=float)
        # Poses are drawn first, so a seed gives the same layout with or without DR
        if poses.randomize:
            cube_xy = np.array([self._uniform(poses.cube_x), self._uniform(poses.cube_y)])
            goal_xy = np.array([self._uniform(poses.goal_x), self._uniform(poses.goal_y)])
            yaw = self._uniform(poses.cube_yaw)
        if dr.enabled:
            surface = self._scale(dr.surface_friction_scale)
            pad = self._scale(dr.pad_friction_scale)
            mass = self._scale(dr.cube_mass_scale)

        for geom in (self._cube_geom, self._table_geom):
            m.geom_friction[geom, 0] *= surface
        # Pads have contact priority, so their friction governs the grasp
        for geom in set.union(*self._pads.values()):
            m.geom_friction[geom, 0] *= pad
        m.body_mass[self._cube_body] *= mass
        m.body_inertia[self._cube_body] *= mass
        mujoco.mj_setConst(m, self.data)

        self.episode_params = {
            "surface_friction": float(m.geom_friction[self._cube_geom, 0]),
            "pad_friction": float(m.geom_friction[min(self._pads["left"]), 0]),
            "cube_mass": float(m.body_mass[self._cube_body]),
            "cube_xy": cube_xy,
            "cube_yaw": yaw,
            "goal_xy": goal_xy,
        }

    def _sample_perturbations(self) -> None:
        p = self.cfg.perturbation
        if not p.enabled:
            return
        for body, magnitude in ((self._cube_body, p.cube_force), (self._arm_body, p.arm_force)):
            start = int(self.np_random.integers(p.start_step[0], p.start_step[1] + 1))
            duration = int(self.np_random.integers(p.duration_steps[0], p.duration_steps[1] + 1))
            angle = self.np_random.uniform(-np.pi, np.pi)
            force = self.dr_level * self._uniform(magnitude) * np.array([np.cos(angle), np.sin(angle), 0.0])
            self._pulses.append((body, start, start + duration, force))

    def _apply_perturbations(self) -> bool:
        self.data.xfrc_applied[:] = 0.0
        active = False
        for body, start, stop, force in self._pulses:
            if start <= self._step_count < stop:
                self.data.xfrc_applied[body, :3] = force
                active = True
        return active

    # ---------------------------------------------------------------- control
    def _solve_ik(self, pos: np.ndarray, yaw: float, q0: np.ndarray, iterations: int) -> np.ndarray:
        """Damped least-squares IK for a downward-pointing tool."""
        m, d = self.model, self._ik_data
        c, s = np.cos(yaw), np.sin(yaw)
        # Columns are the desired site axes; z points down
        target = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q = q0.copy()
        for _ in range(iterations):
            d.qpos[self._qpos_adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rot = d.site_xmat[self._site].reshape(3, 3)
            # 0.5 * sum_i cross(rot[:, i], target[:, i]), written without np.cross (hot path)
            r = target @ rot.T
            err_rot = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
            err = np.concatenate([pos - d.site_xpos[self._site], err_rot])
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self._site)
            jac = np.vstack([jacp[:, self._dof_adr], jacr[:, self._dof_adr]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), *self._joint_range.T)
        return q

    # ------------------------------------------------------------ gym methods
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._reset_state()
        mujoco.mj_resetData(self.model, self.data)
        self._randomize()
        mujoco.mj_resetData(self.model, self.data)

        self._q_target = self._solve_ik(HOME_POS, 0.0, IK_SEED, 200)
        self.data.qpos[self._qpos_adr] = self._q_target
        self.data.ctrl[self._arm_act] = self._q_target
        self.data.ctrl[self._grip_act] = 0.0

        p = self.episode_params
        adr, half = self._cube_qpos, p["cube_yaw"] / 2
        self.data.qpos[adr : adr + 3] = [*p["cube_xy"], TABLE_Z + CUBE_HALF]
        self.data.qpos[adr + 3 : adr + 7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
        self.data.mocap_pos[self._goal_mocap] = [*p["goal_xy"], TABLE_Z + 0.001]
        self._sample_perturbations()
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), self._get_info(perturbed=False)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._target_pos = np.clip(self._target_pos + POS_STEP * action[:3], WORKSPACE_LOW, WORKSPACE_HIGH)
        self._target_yaw = float(np.clip(self._target_yaw + YAW_STEP * action[3], -YAW_LIMIT, YAW_LIMIT))
        self._grip_cmd = float(action[4])
        self._q_target = self._solve_ik(self._target_pos, self._target_yaw, self._q_target, 10)
        self.data.ctrl[self._arm_act] = self._q_target
        self.data.ctrl[self._grip_act] = (self._grip_cmd + 1.0) * 127.5

        perturbed = self._apply_perturbations()
        mujoco.mj_step(self.model, self.data, nstep=self.cfg.frame_skip)
        mujoco.mj_forward(self.model, self.data)  # sync poses and contacts with the new state
        self._step_count += 1

        info = self._get_info(perturbed=perturbed)
        reward = self._reward(info, action)
        terminated = bool(self.data.xpos[self._cube_body][2] < TABLE_Z - 0.05)  # fell off the table
        truncated = self._step_count >= self.cfg.max_episode_steps
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------- task definitions
    def _pad_contacts(self) -> tuple[bool, bool]:
        touching = {"left": False, "right": False}
        for i in range(self.data.ncon):
            pair = {int(g) for g in self.data.contact[i].geom}
            if self._cube_geom in pair:
                for side, pads in self._pads.items():
                    touching[side] |= bool(pair & pads)
        return touching["left"], touching["right"]

    def _is_pinched(self) -> bool:
        """Both pads press on opposite sides of the cube.

        Contact alone is not enough: half-closed pads resting on top of the cube
        touch it with both sides and would otherwise be rewarded as a grasp.
        """
        normals = {side: np.zeros(3) for side in self._pads}
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = (int(g) for g in contact.geom)
            if self._cube_geom not in (g1, g2):
                continue
            other, sign = (g2, -1.0) if g1 == self._cube_geom else (g1, 1.0)
            for side, pads in self._pads.items():
                if other in pads and abs(contact.frame[2]) < 0.5:  # a side face, not top/bottom
                    normals[side] += sign * contact.frame[:3]  # oriented pad -> cube
        left, right = normals["left"], normals["right"]
        scale = np.linalg.norm(left) * np.linalg.norm(right)
        return bool(scale > 0 and left @ right < -0.5 * scale)

    def _get_info(self, perturbed: bool) -> dict:
        cube = self.data.xpos[self._cube_body]
        goal = self.data.mocap_pos[self._goal_mocap]
        left, right = self._pad_contacts()
        grasped = left and right and self._is_pinched()
        height = float(cube[2] - TABLE_Z - CUBE_HALF)
        if grasped and height >= LIFT_HEIGHT:
            self._has_lifted = True
        goal_dist = float(np.linalg.norm(cube[:2] - goal[:2]))
        placed = goal_dist < GOAL_TOLERANCE and abs(height) < 0.01
        speed = np.linalg.norm(self.data.qvel[self._cube_dof : self._cube_dof + 3])
        success = self._has_lifted and placed and not (left or right) and speed < 0.05
        return {
            "is_success": bool(success),
            "is_grasped": bool(grasped),
            "has_lifted": self._has_lifted,
            "is_placed": bool(placed),
            "cube_height": height,
            "goal_distance": goal_dist,
            "ee_cube_distance": float(np.linalg.norm(self.data.site_xpos[self._site] - cube)),
            "perturbation_active": perturbed,
        }

    def _reward(self, info: dict, action: np.ndarray) -> float:
        """Staged reward that ends in a release.

        reach [0, 1] -> grasp + lift [2, 3] -> carry to goal (3, 10.5) -> resting on
        the goal [10.5, 11.5] -> success 15. Carrying pays mostly for closing the
        horizontal distance, then for lowering once over the goal, then for an
        open command when low enough.
        """
        # The command, not the finger position: fingers cannot move until the command
        # drops far enough to let go, so position alone gives no gradient toward release
        open_cmd = (1.0 - action[4]) / 2.0
        if info["is_success"]:
            reward = SUCCESS_REWARD
        elif info["has_lifted"] and info["is_placed"]:
            opening = 1.0 - np.mean(self.data.qpos[self._drivers]) / 0.8
            released = np.clip((opening - GRASP_OPENING) / (1.0 - GRASP_OPENING), 0.0, 1.0)
            reward = PLACED_BASE + 0.5 * open_cmd + 0.5 * released
        elif info["is_grasped"] and info["has_lifted"]:
            cube = self.data.xpos[self._cube_body]
            target = self.data.mocap_pos[self._goal_mocap] + [0.0, 0.0, CUBE_HALF]
            dist = np.linalg.norm(cube - target)
            reward = (CARRY_BASE
                      + 3.0 * (1.0 - np.tanh(2.0 * info["goal_distance"]))  # wide: pulls from anywhere
                      + 1.5 * (1.0 - np.tanh(10.0 * dist))  # fine: lower onto the goal
                      - 0.25 * np.clip((info["cube_height"] - CARRY_MAX_HEIGHT) / 0.1, 0.0, 1.0))
            over_goal = np.clip((LOWER_RADIUS - info["goal_distance"]) / (LOWER_RADIUS - LOWER_FULL_RADIUS),
                                0.0, 1.0)
            reward += LOWER_WEIGHT * over_goal * (1.0 - np.tanh(12.0 * max(info["cube_height"], 0.0)))
            if info["goal_distance"] < GOAL_TOLERANCE:
                reward += RELEASE_WEIGHT * open_cmd * np.clip(1.0 - info["cube_height"] / RELEASE_HEIGHT, 0.0, 1.0)
        elif info["is_grasped"]:
            reward = 2.0 + np.clip(info["cube_height"] / LIFT_HEIGHT, 0.0, 1.0)
        else:
            reward = 1.0 - np.tanh(5.0 * info["ee_cube_distance"])
        return float(reward - 0.01 * np.sum(action[:4] ** 2))

    # ----------------------------------------------------------- observations
    def _noise(self, std: float, size: int) -> np.ndarray:
        std *= self.dr_level
        if not self.cfg.dr.enabled or std <= 0:
            return np.zeros(size)
        return self.np_random.normal(0.0, std, size)

    def _state_obs(self) -> np.ndarray:
        """q(6) qd(6) ee(3) yaw sin/cos(2) opening(1) target-ee(3) cube pos(3)
        cube quat(4) cube vel(3) goal(3) cube-ee(3) goal-cube(3)."""
        d, dr = self.data, self.cfg.dr
        q = d.qpos[self._qpos_adr] + self._noise(dr.joint_pos_noise, 6)
        qd = d.qvel[self._dof_adr] + self._noise(dr.joint_vel_noise, 6)
        ee = d.site_xpos[self._site] + self._noise(dr.position_noise, 3)
        rot = d.site_xmat[self._site].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        opening = [1.0 - np.mean(d.qpos[self._drivers]) / 0.8]
        cube = d.xpos[self._cube_body] + self._noise(dr.position_noise, 3)
        quat = d.qpos[self._cube_qpos + 3 : self._cube_qpos + 7]
        vel = d.qvel[self._cube_dof : self._cube_dof + 3]
        goal = d.mocap_pos[self._goal_mocap] + self._noise(dr.position_noise, 3)
        return np.concatenate(
            [q, qd, ee, [np.sin(yaw), np.cos(yaw)], opening, self._target_pos - ee,
             cube, quat, vel, goal, cube - ee, goal - cube]
        ).astype(np.float32)

    def render_camera(self, camera: str, height: int, width: int, depth: bool = False) -> np.ndarray:
        """Noise-free render: RGB uint8 (H, W, 3), or depth float32 (H, W) in metres."""
        renderer = self._renderers.get((height, width))
        if renderer is None:
            renderer = self._renderers[(height, width)] = mujoco.Renderer(self.model, height, width)
        if depth:
            renderer.enable_depth_rendering()
        else:
            renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def get_rgb(self) -> np.ndarray:
        c, dr = self.cfg, self.cfg.dr
        rgb = self.render_camera(c.camera, c.image_height, c.image_width)
        if dr.enabled and dr.rgb_noise > 0:
            noisy = rgb + self.np_random.normal(0.0, self.dr_level * dr.rgb_noise, rgb.shape)
            rgb = np.clip(noisy, 0, 255).astype(np.uint8)
        return rgb

    def get_depth(self) -> np.ndarray:
        c, dr = self.cfg, self.cfg.dr
        depth = self.render_camera(c.camera, c.image_height, c.image_width, depth=True)
        if dr.enabled:
            depth = depth + self.np_random.normal(0.0, self.dr_level * dr.depth_noise, depth.shape)
            depth[self.np_random.random(depth.shape) < self.dr_level * dr.depth_dropout] = 0.0
        return np.maximum(depth, 0.0).astype(np.float32)[..., None]

    def _get_obs(self):
        state = self._state_obs()
        if not (self.cfg.use_rgb or self.cfg.use_depth):
            return state
        obs = {"state": state}
        if self.cfg.use_rgb:
            obs["rgb"] = self.get_rgb()
        if self.cfg.use_depth:
            obs["depth"] = self.get_depth()
        return obs

    def render(self):
        if self.render_mode == "rgb_array":
            return self.render_camera("scene", 480, 640)
        return None

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
