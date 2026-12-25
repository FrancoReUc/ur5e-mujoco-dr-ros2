# UR5e Pick-and-Place: MuJoCo, Domain Randomization, ROS 2

A UR5e with a Robotiq 2F-85 gripper picking up a cube and placing it in a goal
zone, built to measure how much domain randomization (DR) helps robustness.

![Preview](outputs/milestone1_preview.png)

## Roadmap

- [x] Scene, Gymnasium environment, RGB-D camera, DR and perturbation hooks
- [ ] RL training, with and without DR, and a comparison
- [ ] ONNX export and a ROS 2 Jazzy inference node

## Setup

```bash
mamba create -y -n ur5e_mujoco python=3.12
mamba run -n ur5e_mujoco pip install -e ".[test]"
```

## Run

```bash
mamba run -n ur5e_mujoco pytest
mamba run -n ur5e_mujoco python scripts/smoke_test.py   # writes outputs/milestone1_preview.png
```

The smoke test requires a CUDA GPU. Rendering is headless (EGL, with OSMesa as
the fallback); set `MUJOCO_GL` to override.

## Environment

```python
from ur5e_mujoco import UR5ePickPlaceEnv

env = UR5ePickPlaceEnv("configs/dr.yaml")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

| | |
|---|---|
| Action (5,) | end-effector `dx, dy, dz, dyaw` and gripper, in [-1, 1]; tool points down, joints driven through IK |
| State (40,) | joints, end effector, gripper, cube, goal and relative vectors (see `_state_obs`) |
| Images | optional `rgb` and `depth` (metres) via `use_rgb` / `use_depth`; obs becomes a dict |
| Reward | staged: reach, grasp, lift, carry, release, success |
| Success | `info["is_success"]`: cube was lifted, now rests in the goal zone, released |
| Episode | 200 steps at 20 Hz; ends early only if the cube falls off the table |

| Config | Physics and sensors | Cube / goal pose | Force pushes |
|---|---|---|---|
| `configs/baseline.yaml` | nominal, noise-free | fixed | none |
| `configs/dr.yaml` | randomized friction, mass, noise | randomized | cube and arm |

## Layout

```
assets/             UR5e and 2F-85 from MuJoCo Menagerie (licenses included)
src/ur5e_mujoco/    scene.xml, env.py, dr_config.py, scripted.py (solvability check)
configs/            baseline.yaml, dr.yaml
scripts/            smoke_test.py
tests/              test_env.py
```
