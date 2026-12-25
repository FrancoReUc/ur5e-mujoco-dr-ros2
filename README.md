# UR5e Pick-and-Place: MuJoCo, RGB-D Perception, ONNX, ROS 2

A simulated UR5e with a Robotiq 2F-85 gripper picks up a cube and places it in a
goal zone while external forces push the cube and the arm. A PPO policy trained
with domain randomization (DR) runs closed-loop from an RGB-D camera, exported
to ONNX and deployed as a ROS 2 Jazzy node.

- **Simulation:** MuJoCo, Gymnasium, seeded layouts, physics/sensor DR, force pushes
- **Learning:** PPO (Stable-Baselines3) with a DR curriculum
- **Perception:** RGB-D cube pose estimator; the policy never gets the true cube pose
- **Deployment:** ONNX Runtime on the CPU, two ROS 2 nodes, launch file, end-to-end test

![RGB-D closed-loop rollout under full DR](outputs/m4_rgbd_rollout.gif)

*Full DR with pushes: two successes and one failure (first two successful and
first failed seed, not a random sample).*

## Results

Success rate of one policy (`dr_v4_s0/latest`, one training seed). Evaluation
seeds start at 20000.

| Pipeline | Episodes per condition | Nominal | Full DR + pushes |
|---|---|---|---|
| Privileged state (ground-truth cube) | 100 | 97% | 81% |
| Closed-loop RGB-D, in process | 100 | **92%** | **74%** |
| Closed-loop RGB-D + ONNX over ROS 2 Jazzy topics | 100 | **93%** | **75%** |

All three rows use the same 100 seeds (20000-20099). Over ROS 2 the success rate
is 93% nominal and 75% full DR, against 92% and 74% for the same RGB-D pipeline
run in process. Per-episode success agrees with the in-process run on 97 of the
100 nominal seeds and 91 of the 100 full-DR seeds; the seeds that differ go both
ways. A gap of one point is well inside the sampling uncertainty of 100 episodes.

### ONNX export

| | |
|---|---|
| Model | 312 kB, opset 17, observation normalization and action clipping inside the graph |
| Parity with SB3 (deterministic) | max abs difference 4.2e-06 over 500 observations (250 random, 250 from RGB-D rollouts) |
| CPU latency, batch 1, 1 thread | median 8.4 µs, mean 8.5 µs (10000 calls) |

### ROS 2 closed loop

![Architecture](outputs/m5_ros2_architecture.png)

| 100 episodes per condition, seeds 20000-20099 | Nominal | Full DR + pushes |
|---|---|---|
| Success / grasp / lift | 93% / 100% / 100% | 75% / 98% / 97% |
| Control loop rate (lock step) | 136 Hz | 43 Hz |
| Latency per step, render to action, median / p95 | 6.3 / 9.2 ms | 22.6 / 26.2 ms |
| Warm-up (first step of a run, not in the line above) | 214 ms | 220 ms |

One run on one machine (images rendered with EGL on an RTX 4070 SUPER;
perception and policy on the CPU). Full DR is slower mainly because of the
simulated camera noise. Numbers: [`outputs/m5_ros2_e2e.json`](outputs/m5_ros2_e2e.json).

- **Transport is exact.** Run under the same Python as the nodes, the in-process
  pipeline produced bit-identical actions on all 10 episodes of the earlier 5-episode check.
- **The two Pythons are not.** The conda env (numpy 2) and ROS (system numpy
  1.26) differ in the last floating-point bits of the simulator state. Contact
  dynamics amplify this, so some trajectories drift apart late under DR (from
  step 188 on) although no outcome changed here. Against the PyTorch policy they
  part earlier, from the ONNX rounding difference.
- **Large images need a larger shared-memory segment.** With Fast DDS defaults
  the loop stalled for about 3 s at times;
  [`fastdds_shm.xml`](ros2_ws/src/ur5e_mujoco_ros2/config/fastdds_shm.xml), which
  the nodes load themselves, removed the stalls.

### Perception and training

![Privileged vs RGB-D](outputs/m4_rgbd_comparison.png)
![Training curves](outputs/dr_v4_curves.png)

## Reproduce

Needs Ubuntu with [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) and
[Miniforge](https://github.com/conda-forge/miniforge) (Python 3.12 in both).

```bash
mamba create -y -n ur5e_mujoco python=3.12
mamba run -n ur5e_mujoco pip install -e ".[test]"
export MUJOCO_GL=egl
```

Checkpoints are not in git; the exported ONNX policy is, so the ROS 2 demo runs
from a fresh clone. Evaluation, export and the end-to-end test need the
checkpoint. To train it again (about 17 min on an RTX 4070 SUPER; a new run is
not guaranteed to give the same weights):

```bash
mamba run -n ur5e_mujoco python scripts/train.py --config configs/dr.yaml --timesteps 8000000 \
    --seed 0 --run-name dr_v4_s0 --dr-curriculum-frac 0.25 --ent-coef 0.01
```

```bash
mamba run -n ur5e_mujoco pytest
mamba run -n ur5e_mujoco python scripts/eval_rgbd.py      # 100 episodes per mode and config
mamba run -n ur5e_mujoco python scripts/export_onnx.py    # ONNX, parity, latency

# ROS 2 package (system Python; leave the conda env deactivated)
cd ros2_ws
source /opt/ros/jazzy/setup.bash
PYTHONNOUSERSITE=1 colcon build --symlink-install
source install/setup.bash
ros2 launch ur5e_mujoco_ros2 closed_loop.launch.py config:=configs/dr.yaml seed:=20000 episodes:=100
cd ..

# End-to-end test: both nodes, both configs, compared with in-process runs
mamba run -n ur5e_mujoco python scripts/test_ros2_e2e.py
# 100 episodes per config over ROS 2 only (the committed outputs/m5_ros2_e2e.json)
mamba run -n ur5e_mujoco python scripts/test_ros2_e2e.py --episodes 100 --timeout 2400 --skip-reference
```

`eval_rgbd.py`, `export_onnx.py` and the end-to-end test overwrite their files in
`outputs/`.

The nodes run on `/usr/bin/python3`, which has `rclpy` but not MuJoCo or ONNX
Runtime. [`bootstrap.py`](ros2_ws/src/ur5e_mujoco_ros2/ur5e_mujoco_ros2/bootstrap.py)
*appends* the conda env's `site-packages` to `sys.path`, so system packages still
win and nothing is installed into either Python. If the env is not in
`~/miniforge3`, set `UR5E_SITE_PACKAGES`.

### Interfaces

| Topic | Type | Content |
|---|---|---|
| `/front_rgbd/image_raw` | `sensor_msgs/Image` | `rgb8`, 640x480 |
| `/front_rgbd/depth/image_raw` | `sensor_msgs/Image` | `32FC1`, metres, 0 = dropped pixel |
| `/front_rgbd/camera_info` | `sensor_msgs/CameraInfo` | intrinsics; pose is the static TF `world` -> `front_rgbd_optical_frame` |
| `/ur5e/proprio` | `std_msgs/String` | JSON: episode, seed, step, image stamp, `q`, `qd`, `ee`, `ee_yaw_sin_cos`, `gripper_opening`, `target_minus_ee`, `goal` |
| `/ur5e/action` | `std_msgs/Float32MultiArray` | 5 values; `layout.dim[0].label` = `episode:step` |
| `/joint_states` | `sensor_msgs/JointState` | arm joints (noisy under DR) |
| `/ur5e/episode_status` | `std_msgs/String` | JSON: step, success, done, seed, episode (ground truth, monitoring only) |

The simulation advances only when the action for the current step arrives, so
results do not depend on timing. It is not a real-time controller.

## Limitations

- Simulation only. These numbers say nothing about a real robot or camera.
- The estimator assumes a red 4 cm cube that stays upright.
- The camera is static and exactly calibrated; lighting, colours and camera pose
  are not randomized.
- The goal position and end-effector pose are given (noisy under DR), not perceived.
- One policy from one training seed. The 100-episode results have a sampling
  uncertainty of several points.
- No controlled with/without DR comparison for the final reward: the 3-seed
  benchmark below used an earlier reward with which DR training failed.
- Lock-step ROS 2 loop: no real-time behaviour, latency tolerance or
  `ros2_control` hardware interface was tested.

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
| Reward | staged per step: reach [0, 1], grasp+lift [2, 3], carry (3, 10.5) (includes lowering over the goal and an open command when low), placed [10.5, 11.5], success 15 |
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

![Scene preview](outputs/milestone1_preview.png)

## Layout

```
assets/             UR5e and 2F-85 from MuJoCo Menagerie (licenses included)
src/ur5e_mujoco/    scene.xml, env.py, perception.py, onnx_policy.py, dr_config.py, rl.py, scripted.py
ros2_ws/src/        ur5e_mujoco_ros2: sim node, policy node, launch file, DDS profile
configs/            baseline.yaml, dr.yaml
scripts/            train, eval, eval_rgbd, export_onnx, test_ros2_e2e, plots, smoke_test
outputs/            figures, GIFs, result JSON, exported ONNX policy
tests/              environment, training/eval, perception, ONNX, ROS 2 hand-over
```

## Development history

Earlier milestones in order, including the runs that failed.

### Train and evaluate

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
uses seeds from 10000; `eval.py` defaults to seeds from 20000 and to one process on
the CPU (`--n-envs`, `--device` to change).

### Baseline result

PPO, 3.0M steps, 24 envs, 400 s on an RTX 4070 SUPER (one training seed, 20
evaluation episodes per config, same layouts in both):

| Evaluated on | Success | Grasp | Lift |
|---|---|---|---|
| `baseline.yaml` (nominal) | 95% | 100% | 100% |
| `dr.yaml` (physics DR, noise, pushes) | 75% | 100% | 95% |

![Training curves](outputs/baseline_curves.png)
![Rollout](outputs/baseline_rollout.gif)

### Baseline vs DR benchmark (3 seeds)

PPO, 3.0M steps per run, identical hyperparameters and reward; only the training
config differs. Each `best.zip` is evaluated on 100 deterministic episodes per
config, with the same episode seeds (20000-20099) for every policy.

**Result: at this budget, DR training did not learn the task.** All three DR seeds
grasp and lift the cube but never release it on the goal. One of the three
Baseline seeds fails in a similar way, so this comparison does **not** show how DR
affects the robustness of a working policy.

Success rate:

| Run | Trained on | Seed | Nominal | DR + perturbations | Train time |
|---|---|---|---|---|---|
| `baseline_ppo` | nominal | 0 | 95% | 68% | 399.6 s |
| `baseline_s1` | nominal | 1 | 3% | 5% | 420.8 s |
| `baseline_s2` | nominal | 2 | 86% | 29% | 407.8 s |
| **Baseline mean ± std** | | | **61.3 ± 50.7%** | **34.0 ± 31.8%** | |
| `dr_s0` | DR | 0 | 0% | 0% | 413.7 s |
| `dr_s1` | DR | 1 | 0% | 0% | 421.6 s |
| `dr_s2` | DR | 2 | 0% | 0% | 427.2 s |
| **DR mean ± std** | | | **0.0 ± 0.0%** | **0.0 ± 0.0%** | |

Grasp and lift rates (mean ± std over seeds):

| Trained on | Nominal grasp / lift | DR + perturbations grasp / lift |
|---|---|---|
| Baseline | 98.3 ± 2.9% / 96.0 ± 5.3% | 91.0 ± 4.0% / 76.0 ± 13.5% |
| DR | 97.7 ± 3.2% / 97.7 ± 3.2% | 98.0 ± 2.6% / 97.0 ± 2.6% |

The DR policies' high lift rate is not a robustness win: they keep holding the
cube. At the last step of 20 nominal episodes, `dr_s0` holds it about 5 cm above
the table near the edge of the goal zone, while `dr_s1` and `dr_s2` hold it about
0.5 m from the goal. `baseline_s1` holds it inside the goal zone without letting
go (`end_state_nominal` in the JSON). A likely explanation, not yet tested, is that
holding already earns a steady reward of 3-4 per step and PPO did not explore the
release.

![Comparison](outputs/m3_dr_comparison.png)

The GIF shows the best DR policy (`dr_s0`; all tie at 0% success, so reward
decides) on seeds 20023, 20071 and 20088, picked for strong pushes. **All three
fail.** Arrows mark the external forces; pushes play at half speed.

![DR policy under pushes](outputs/dr_perturbed_rollout.gif)

Reproduce (needs `checkpoints/baseline_ppo`, trained with the command above):

```bash
mamba run -n ur5e_mujoco bash scripts/train_seeds.sh       # 5 runs, one at a time
mamba run -n ur5e_mujoco python scripts/benchmark_dr.py    # JSON, figure, GIF
```

Numbers: [`outputs/m3_dr_benchmark.json`](outputs/m3_dr_benchmark.json). The std
is the sample std over 3 seeds; with outcomes this split, read the per-seed values.
Training curves evaluate each group on its own training config.

### Release reward and DR curriculum (1-seed pilot)

The table above used the earlier reward. In it, `dr_s0` and `baseline_s1` held the
cube because the policy's gripper output had saturated closed and the release term
only looked at finger position, which gives no gradient until the fingers let go
([diagnosis](outputs/dr_v2_diagnosis.json)). The reward now pays for an open
*command* low over the goal. `train.py --dr-curriculum-frac 0.35` ramps DR, noise
and pushes from zero; evaluation always runs at full strength.

**The pilot failed: `dr_v2_s0` scores 0% nominal and 0% under DR** (100 episodes;
lift 95% / 94%). It lifts the cube and holds it high, about 0.32 m from the goal,
as `dr_s1` and `dr_s2` did before. It never reaches the release stage, so the
release change is covered by unit tests only, not by a trained policy. Numbers:
[`outputs/dr_v2_pilot_eval.json`](outputs/dr_v2_pilot_eval.json). The GIF shows
three failed episodes picked for strong pushes.

![Pilot curves](outputs/dr_v2_pilot_curves.png)
![Pilot rollout](outputs/dr_v2_pilot_rollout.gif)

### Carry reward fix (1-seed pilot)

The carry reward was nearly flat 0.3 m from the goal. It now has a wide
horizontal term, `2.85 + 3 (1 - tanh(2 d_xy)) + 1.5 (1 - tanh(10 d))`, a small
penalty above 0.18 m, and placed pays at least 7.7.

**`dr_v3_s0` still scores 0% nominal and 0% under DR** (100 episodes; lift 99%).
It now carries the cube close to the goal (median 3-5 cm horizontally with
`best.zip`), but holds it about 13 cm up with the gripper closed and never places
it. Training reward was still rising at 3M steps; whether a longer run would learn
the last step is untested. Numbers:
[`outputs/dr_v3_eval.json`](outputs/dr_v3_eval.json). The GIF shows three failed
episodes picked for strong pushes.

![v3 curves](outputs/dr_v3_curves.png)
![v3 rollout](outputs/dr_v3_rollout.gif)

### Milestone 3D: lowering and release reward (`dr_v4_s0`)

The reward now pays for lowering onto the goal. PPO on `dr.yaml`, 8.0M steps,
DR curriculum over the first 2.0M, `--ent-coef 0.01`, 17.2 min, one training
seed. 100 episodes per config (seeds 20000-20099):

| Checkpoint | Nominal success | Full DR + pushes success |
|---|---|---|
| `best` (2.0M steps) | 91% | 77% |
| `latest` (8.0M steps) | 97% | 81% |

This is not a DR-vs-baseline comparison: the earlier runs above used a different
reward and fewer steps. Under full DR, `best` reaches success in 91 episodes but
keeps it to the end in 77. In 13 of the 14 lost episodes the push on the cube was
still active or pending at first success.

![v4 rollout](outputs/dr_v4_rollout.gif)

### Milestone 4: closed-loop RGB-D perception

The `dr_v4_s0/latest` policy (not retrained) runs with the cube information
estimated from the `front_rgbd` camera (640x480) instead of the simulator state.
100 episodes per config, seeds 20000-20099:

| Observation | Nominal success | Full DR + pushes success |
|---|---|---|
| Privileged state | 97% | 81% |
| **RGB-D closed loop** | **92%** | **74%** |
| Ablation: cube position only replaced (leaky) | 96% | 79% |

| RGB-D closed loop | Nominal | Full DR + pushes |
|---|---|---|
| Grasp / lift rate | 100% / 100% | 98% / 97% |
| Cube error before grasp, unoccluded, median / mean | 0.54 / 0.59 mm | 0.71 / 1.01 mm |
| Cube error while grasped (estimate fed to policy), median / mean | 1.7 / 3.6 mm | 8.5 / 9.0 mm |
| Detection rate before grasp | 100% | 100% |
| Render (+ simulated sensor noise) / estimator / policy, ms per step | 2.3 / 1.5 / 0.3 | 14.0 / 1.8 / 0.5 |

Images are rendered on a GPU (EGL, RTX 4070 SUPER); the estimator and the policy
run on the CPU. Latencies are from one run on one machine.

How it works (`src/ur5e_mujoco/perception.py`):

- Red pixels are back-projected with the depth image, then an upright 4 cm cube
  is fitted to the points (centre and yaw).
- Grasp flag from proprioception only: gripper commanded shut, fingers stalled
  at the cube's width, last estimate near the end effector. While held, the cube
  follows the end effector. The simulator's contact or grasp flags are not used.
- Position, `cube - ee` and `goal - cube` come from the estimate, the quaternion
  from the fitted yaw, and the velocity is zero. The estimator never receives the
  simulator; a test scrambles the ground-truth slots and checks that the output
  does not change.

The ablation row still sees ground truth through the quaternion, velocity and
relative vectors, so it is not a perception result. The gap between it and the
closed-loop row is 4-5 points; which of those slots causes it was not isolated,
and 100 episodes are too few to call a gap of this size significant.

Limits: the estimator assumes a known cube size and colour, an upright cube and
an exactly calibrated static camera. `dr.yaml` does not randomize lighting,
colours or the camera pose. These numbers say nothing about a real camera.

```bash
python scripts/eval_rgbd.py   # one process; JSON, figure and GIF in outputs/
```

