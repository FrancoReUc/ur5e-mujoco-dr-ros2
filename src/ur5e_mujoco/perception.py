"""Closed-loop RGB-D estimate of the cube pose from the ``front_rgbd`` camera.

``CubeTracker`` is the estimator. It only ever receives images, camera
calibration, proprioception and the gripper command: it has no access to the
simulator, so it cannot read the ground-truth cube pose.
``RGBDObservationWrapper`` renders the camera and overwrites every
cube-dependent slot of the privileged state observation with the estimate.
"""

from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

CAMERA = "front_rgbd"
IMAGE_HEIGHT, IMAGE_WIDTH = 480, 640
HALF = 0.02  # m, known cube half size (object model)

# Slots of UR5ePickPlaceEnv._state_obs
EE, EE_YAW, OPENING = slice(12, 15), slice(15, 17), 17
CUBE_POS, CUBE_QUAT, CUBE_VEL = slice(21, 24), slice(24, 28), slice(28, 31)
GOAL, CUBE_EE, GOAL_CUBE = slice(31, 34), slice(34, 37), slice(37, 40)

MIN_PIXELS = 30  # fewer red pixels than this: cube counts as hidden
MAX_POINTS = 400  # points used by the box fit
# Grasp flag from proprioception: the fingers are commanded shut but stall on an object
HELD_OPENING = (0.25, 0.62)  # opening fraction while the pads touch the 4 cm cube
STALL = 0.02  # largest opening change per control step that counts as stalled
GRASP_REACH = 0.04  # m, last estimate must be this close to the end effector
SLIP_DISTANCE = 0.05  # m, visual vs kinematic disagreement that ends a grasp


@dataclass
class Camera:
    """Pinhole model in the MuJoCo/OpenGL frame: +X right, +Y up, -Z forward."""

    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray  # camera -> world rotation
    t: np.ndarray  # camera position in the world

    @classmethod
    def from_mujoco(cls, model, data, name: str, height: int, width: int) -> "Camera":
        cam = model.camera(name).id
        f = 0.5 * height / np.tan(0.5 * np.deg2rad(model.cam_fovy[cam]))  # square pixels
        return cls(f, f, width / 2, height / 2,
                   data.cam_xmat[cam].reshape(3, 3).copy(), data.cam_xpos[cam].copy())

    def backproject(self, u: np.ndarray, v: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """World points (N, 3) of pixel columns ``u``, rows ``v``; depth is along the optical axis."""
        x = (u + 0.5 - self.cx) / self.fx * depth
        y = -(v + 0.5 - self.cy) / self.fy * depth  # image rows grow downward
        return np.stack([x, y, -depth], axis=-1) @ self.R.T + self.t

    def project(self, points: np.ndarray) -> np.ndarray:
        """Continuous pixel coordinates (N, 2) of world points."""
        p = (np.atleast_2d(points) - self.t) @ self.R
        return np.stack([self.cx - self.fx * p[:, 0] / p[:, 2], self.cy + self.fy * p[:, 1] / p[:, 2]], axis=-1)


def red_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels of the red cube: red at least twice green and blue (the tan table is ~1.3x)."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return (r > 50) & (r > 2 * g) & (r > 2 * b)


def wrap_yaw(yaw: float) -> float:
    """A cube looks the same every 90 degrees; report the angle in [-45, 45)."""
    return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def fit_box(points: np.ndarray, center: np.ndarray, yaw: float, iterations: int = 12):
    """Fit an upright cube surface to points: Gauss-Newton on (x, y, z, yaw) with Huber weights.

    A weak prior at the initial centre fixes the directions that the visible
    faces leave unconstrained. Returns ``(center, yaw, mean_abs_residual)``.
    """
    theta = np.array([*center, yaw], dtype=float)
    start = theta[:3].copy()
    prior = len(points) * np.array([2e-3, 2e-3, 2e-3, 0.0])

    def residuals(theta):
        c, s = np.cos(theta[3]), np.sin(theta[3])
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        q = (points - theta[:3]) @ rot
        d = np.abs(q) - HALF
        outside = np.maximum(d, 0.0)
        norm = np.linalg.norm(outside, axis=1)
        inside = norm == 0.0
        value = np.where(inside, d.max(axis=1), norm)
        grad = outside / np.where(inside, 1.0, norm)[:, None]
        grad[inside, np.argmax(d[inside], axis=1)] = 1.0
        grad *= np.sign(q)
        jac = np.empty((len(points), 4))
        jac[:, :3] = -grad @ rot.T
        jac[:, 3] = grad[:, 0] * q[:, 1] - grad[:, 1] * q[:, 0]
        return value, jac

    for _ in range(iterations):
        value, jac = residuals(theta)
        weight = np.minimum(1.0, 0.003 / np.maximum(np.abs(value), 1e-9))
        hessian = (jac * weight[:, None]).T @ jac + np.diag(prior + [0.0, 0.0, 0.0, 1e-6])
        gradient = jac.T @ (weight * value) + prior * (theta - [*start, 0.0])
        step = -np.linalg.solve(hessian + 1e-9 * np.eye(4), gradient)
        step *= min(1.0, 0.01 / max(np.linalg.norm(step[:3]), 1e-9))
        theta += step
        if np.linalg.norm(step[:3]) < 1e-5:
            break
    return theta[:3], float(theta[3]), float(np.abs(residuals(theta)[0]).mean())


@dataclass
class Detection:
    position: np.ndarray  # cube centre, world
    yaw: float
    pixels: int
    bbox: tuple[int, int, int, int]  # u0, v0, u1, v1


def detect_cube(rgb: np.ndarray, depth: np.ndarray, camera: Camera,
                yaw_guess: float | None = None) -> Detection | None:
    """Cube centre and yaw from one RGB-D frame, or None if too little of it is visible."""
    mask = red_mask(rgb) & (depth > 0)
    # Drop the silhouette rim: antialiased colour there can carry background depth
    inner = mask.copy()
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    v, u = np.nonzero(inner)
    if len(u) < MIN_PIXELS:
        return None
    points = camera.backproject(u, v, depth[v, u])
    keep = np.linalg.norm(points - np.median(points, axis=0), axis=1) < 2.5 * HALF
    if keep.sum() < MIN_PIXELS:
        return None
    points, u, v = points[keep], u[keep], v[keep]
    sample = points[:: max(1, len(points) // MAX_POINTS)]
    # Initial centre: median visible surface point pushed away from the camera
    surface = np.median(points, axis=0)
    ray = surface - camera.t
    start = surface + 0.8 * HALF * ray / np.linalg.norm(ray)
    guesses = [np.pi / 8, -np.pi / 8] if yaw_guess is None else [yaw_guess]
    center, yaw, _ = min((fit_box(sample, start, g) for g in guesses), key=lambda fit: fit[2])
    bbox = (int(u.min()), int(v.min()), int(u.max()), int(v.max()))
    return Detection(center, wrap_yaw(yaw), int(len(u)), bbox)


class CubeTracker:
    """Temporal filter over detections, with an end-effector kinematic fallback.

    While held, the cube is ``ee + offset`` (offset recorded at grasp onset and
    refined by consistent detections). While not held, the latest detection is
    used; if the cube is hidden or mostly hidden, the previous estimate is kept.
    """

    DEFAULT_POSITION = np.array([0.46, -0.12, 0.42])  # only before the first detection

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.position = self.DEFAULT_POSITION.copy()
        self.yaw = 0.0
        self.seen = False
        self.held = False
        self.detection: Detection | None = None
        self._offset = np.zeros(3)
        self._grasp_yaws = (0.0, 0.0)  # (end effector, cube) at grasp onset
        self._opening = 1.0
        self._full_pixels = 0
        self._disagree = 0

    def update(self, rgb, depth, camera: Camera, ee: np.ndarray, ee_yaw: float,
               opening: float, grip_cmd: float):
        """Return ``(position, yaw)`` of the cube. ``grip_cmd`` > 0 means closing."""
        det = self.detection = detect_cube(rgb, depth, camera, self.yaw if self.seen else None)
        stalled = abs(opening - self._opening) < STALL
        self._opening = opening
        in_range = HELD_OPENING[0] < opening < HELD_OPENING[1]

        if self.held:
            if grip_cmd < 0 and opening > HELD_OPENING[1] or opening < HELD_OPENING[0]:
                self.held = False  # released, or the fingers closed past the cube
        elif grip_cmd > 0 and in_range and stalled and np.linalg.norm(self.position - ee) < GRASP_REACH:
            self.held, self._disagree = True, 0
            self._offset = self.position - ee
            self._grasp_yaws = (ee_yaw, self.yaw)

        if self.held:
            turn = ee_yaw - self._grasp_yaws[0]
            c, s = np.cos(turn), np.sin(turn)
            offset = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ self._offset
            self.position = ee + offset
            self.yaw = wrap_yaw(self._grasp_yaws[1] + turn)
            if det is not None and det.pixels > 0.3 * self._full_pixels:
                error = det.position - self.position
                if np.linalg.norm(error) < SLIP_DISTANCE:
                    self._disagree = 0
                    self._offset += 0.2 * (np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ error)
                else:
                    self._disagree += 1
                    if self._disagree >= 3:  # slipped out or knocked away
                        self.held, self.position, self.yaw = False, det.position, det.yaw
        elif det is not None:
            self._full_pixels = max(self._full_pixels, det.pixels)
            mostly_hidden = det.pixels < 0.35 * self._full_pixels
            if not (self.seen and mostly_hidden and np.linalg.norm(det.position - self.position) < 0.03):
                self.position, self.yaw = det.position, det.yaw
            self.seen = True
        return self.position.copy(), self.yaw


def capture_rgbd(env, rng: np.random.Generator, height: int = IMAGE_HEIGHT, width: int = IMAGE_WIDTH):
    """Render the sensor of an unwrapped env: ``(rgb, depth, camera)``, with DR noise from ``rng``."""
    dr, level = env.cfg.dr, env.dr_level
    rgb = env.render_camera(CAMERA, height, width)
    depth = env.render_camera(CAMERA, height, width, depth=True)
    if dr.enabled and level > 0:
        if dr.rgb_noise > 0:
            noisy = rgb + rng.normal(0.0, level * dr.rgb_noise, rgb.shape).astype(np.float32)
            rgb = np.clip(noisy, 0, 255).astype(np.uint8)
        depth = depth + rng.normal(0.0, level * dr.depth_noise, depth.shape).astype(np.float32)
        depth[rng.random(depth.shape) < level * dr.depth_dropout] = 0.0
    camera = Camera.from_mujoco(env.model, env.data, CAMERA, height, width)
    return rgb, np.maximum(depth, 0.0).astype(np.float32), camera


def noise_rng(seed: int) -> np.random.Generator:
    """Camera noise generator of the episode reset with ``seed``."""
    return np.random.default_rng([seed, 1])


def observe_with_estimate(tracker: CubeTracker, obs: np.ndarray, rgb: np.ndarray, depth: np.ndarray,
                          camera: Camera, grip_cmd: float, leaky: bool = False) -> np.ndarray:
    """Update the tracker and return ``obs`` with its cube-dependent slots replaced by the estimate."""
    ee = obs[EE].astype(float)
    position, yaw = tracker.update(
        rgb, depth, camera, ee, float(np.arctan2(*obs[EE_YAW])), float(obs[OPENING]), grip_cmd)
    out = obs.copy()
    out[CUBE_POS] = position
    if not leaky:
        out[CUBE_QUAT] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        out[CUBE_VEL] = 0.0
        out[CUBE_EE] = position - ee
        out[GOAL_CUBE] = obs[GOAL] - position
    return out


class RGBDObservationWrapper(gym.Wrapper):
    """Replace the cube information of the state observation with the RGB-D estimate.

    Position, ``cube - ee`` and ``goal - cube`` come from the tracker, the
    quaternion from the fitted yaw (upright cube assumed) and the velocity is
    zero. Proprioception and goal slots pass through unchanged.

    ``leaky=True`` replaces the position only, so the policy still sees ground
    truth through the other slots. It exists for the ablation and nothing else.

    Camera noise follows the env's DR settings but uses its own generator, so
    a seed gives the same layout, pushes and state noise as a privileged run.
    """

    def __init__(self, env: gym.Env, leaky: bool = False, height: int = IMAGE_HEIGHT, width: int = IMAGE_WIDTH):
        super().__init__(env)
        base = env.unwrapped
        if base.cfg.use_rgb or base.cfg.use_depth:
            raise ValueError("wrap a state-observation env; the wrapper renders its own images")
        self.leaky, self.height, self.width = leaky, height, width
        self.tracker = CubeTracker()
        self._rng = np.random.default_rng(0)
        self.rgb = self.depth = self.camera = None

    def _capture(self) -> None:
        """Render the sensor: RGB uint8 and metric depth float32, with DR noise."""
        self.rgb, self.depth, self.camera = capture_rgbd(self.env.unwrapped, self._rng, self.height, self.width)

    def _estimate(self, obs: np.ndarray, grip_cmd: float) -> np.ndarray:
        self._capture()
        return observe_with_estimate(self.tracker, obs, self.rgb, self.depth, self.camera, grip_cmd, self.leaky)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._rng = noise_rng(seed)
        self.tracker.reset()
        return self._estimate(obs, -1.0), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        grip_cmd = float(np.clip(action[4], -1.0, 1.0))
        return self._estimate(obs, grip_cmd), reward, terminated, truncated, info
