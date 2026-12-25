# UR5e Pick-and-Place: MuJoCo, Domain Randomization, ROS 2

A UR5e with a Robotiq 2F-85 gripper picking up a cube and placing it in a goal
zone, built to measure how much domain randomization (DR) helps robustness.

![Preview](outputs/milestone1_preview.png)

## Roadmap

- [x] Scene, Gymnasium environment, RGB-D camera, DR and perturbation hooks
- [x] Training and evaluation pipeline, state-based baseline policy
- [ ] DR training and the with/without comparison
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

## Train and evaluate

Set `MUJOCO_GL=egl` for headless rendering. State observations only for now.

```bash
python scripts/train.py --config configs/baseline.yaml --algo ppo \
    --timesteps 3000000 --seed 0 --run-name baseline_ppo      # --algo sac also works
python scripts/eval.py --checkpoint checkpoints/baseline_ppo/best.zip \
    --config configs/baseline.yaml configs/dr.yaml --labels nominal dr_perturbed \
    --episodes 20 --output outputs/baseline_eval.json --video outputs/baseline_rollout.gif
python scripts/plot_curves.py --run-name baseline_ppo --output outputs/baseline_curves.png
python scripts/camera_preview.py                              # overhead vs front camera
```

Each run writes `early` (~15%), `mid` (~50%), `best` (eval success, then reward)
and `latest` checkpoints with their VecNormalize statistics to
`checkpoints/<run>/`, CSV/JSON logs to `outputs/runs/<run>/` and TensorBoard
logs to `outputs/tb/<run>/`. None of these are tracked by git. Model selection
uses seeds from 10000; `eval.py` defaults to seeds from 20000.

### Baseline result

PPO, 3.0M steps, 24 envs, 400 s on an RTX 4070 SUPER (one training seed, 20
evaluation episodes per config, same layouts in both):

| Evaluated on | Success | Grasp | Lift |
|---|---|---|---|
| `baseline.yaml` (nominal) | 95% | 100% | 100% |
| `dr.yaml` (physics DR, noise, pushes) | 75% | 100% | 95% |

![Training curves](outputs/baseline_curves.png)
![Rollout](outputs/baseline_rollout.gif)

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
| Reward | staged per step: reach [0, 1], grasp+lift [2, 3], carry [3, 4], placed [5, 6], success 10 |
| Grasp | both pads press opposite side faces of the cube (contact alone does not count) |
| Cameras | `camera:` `overhead` (default), `front_rgbd` (arm does not hide the cube before the grasp) or `scene` |
| Success | `info["is_success"]`: cube was lifted, now rests in the goal zone, released |
| Episode | 200 steps at 20 Hz; ends early only if the cube falls off the table |

| Config | Cube / goal pose | Physics | Observation noise | Force pushes |
|---|---|---|---|---|
| `configs/baseline.yaml` | randomized | nominal | none | none |
| `configs/dr.yaml` | randomized, same ranges | friction, cube mass | state and camera | cube and arm |

Pose randomization (`poses:`) is independent of DR (`dr:`). Both configs share
the same ranges, and a given seed yields the same layout in both.

## Layout

```
assets/             UR5e and 2F-85 from MuJoCo Menagerie (licenses included)
src/ur5e_mujoco/    scene.xml, env.py, dr_config.py, rl.py, scripted.py (solvability check)
configs/            baseline.yaml, dr.yaml
scripts/            train.py, eval.py, plot_curves.py, camera_preview.py, smoke_test.py
tests/              test_env.py, test_rl.py
```
