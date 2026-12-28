# UR5e Pick-and-Place: MuJoCo, RGB-D Perception, ONNX, ROS 2

A simulated UR5e arm with a Robotiq 2F-85 gripper picks up a cube and places it
in a goal zone while external forces push the cube and the arm. A PPO policy
trained with domain randomization (DR) runs closed loop from an RGB-D camera,
with the cube pose estimated from the images instead of read from the simulator.
The policy is exported to ONNX and deployed as a ROS 2 Jazzy node.

![RGB-D closed-loop rollout under full DR](outputs/m4_rgbd_rollout.gif)

*Closed-loop RGB-D under full DR with pushes. The GIF shows the first two
successful seeds and the first failed seed, not a random sample.*

## Results

One policy (`dr_v4_s0/latest`, one training seed), 100 episodes per condition,
seeds 20000-20099.

| Pipeline | Nominal | Full DR + pushes |
|---|---|---|
| Privileged state (ground-truth cube) | 97% | 81% |
| Closed-loop RGB-D, in process | **92%** | **74%** |
| Closed-loop RGB-D + ONNX over ROS 2 Jazzy | **93%** | **75%** |

| | Nominal | Full DR + pushes |
|---|---|---|
| RGB-D localization error before grasp, median / mean | 0.54 / 0.59 mm | 0.71 / 1.01 mm |
| ROS 2 control loop rate (lock step) | 136 Hz | 43 Hz |
| ROS 2 latency per step, median / p95 | 6.3 / 9.2 ms | 22.6 / 26.2 ms |

The ROS 2 run agrees with the in-process RGB-D run on 97 of 100 nominal seeds
and 91 of 100 full-DR seeds. A one-point gap is within the sampling uncertainty
of 100 episodes.

The ONNX model is 312 kB and includes observation normalization and action
clipping. Its largest difference from Stable-Baselines3 is 4.2e-06 over 500
observations, and its median CPU latency is 8.4 us.

![Privileged state vs RGB-D](outputs/m4_rgbd_comparison.png)

![ROS 2 architecture](outputs/m5_ros2_architecture.png)

![Training curves](outputs/dr_v4_curves.png)

## Quickstart

Ubuntu with ROS 2 Jazzy and Miniforge, Python 3.12 in both.

```bash
mamba create -y -n ur5e_mujoco python=3.12
mamba run -n ur5e_mujoco pip install -e ".[test]"
export MUJOCO_GL=egl

mamba run -n ur5e_mujoco pytest
mamba run -n ur5e_mujoco python scripts/eval_rgbd.py
mamba run -n ur5e_mujoco python scripts/export_onnx.py

cd ros2_ws
source /opt/ros/jazzy/setup.bash
PYTHONNOUSERSITE=1 colcon build --symlink-install
cd ..

mamba run -n ur5e_mujoco python scripts/test_ros2_e2e.py --episodes 100 --timeout 2400 --skip-reference
```

The exported ONNX policy is in the repository. Evaluation and export need the
training checkpoint, which is not in git. To train it again (about 17 min on an
RTX 4070 SUPER):

```bash
mamba run -n ur5e_mujoco python scripts/train.py --config configs/dr.yaml --timesteps 8000000 \
    --seed 0 --run-name dr_v4_s0 --dr-curriculum-frac 0.25 --ent-coef 0.01
```

## Repository layout

```
assets/             UR5e and Robotiq 2F-85 models from MuJoCo Menagerie
src/ur5e_mujoco/    environment, domain randomization, RGB-D perception, ONNX policy
ros2_ws/src/        ROS 2 package: simulation node, RGB-D policy node, launch file
configs/            baseline.yaml and dr.yaml
scripts/            training, evaluation, ONNX export, ROS 2 end-to-end test, plots
outputs/            figures, GIFs, result JSON files, exported ONNX policy
tests/              environment, training, perception, ONNX and ROS 2 tests
```

## Limitations

- Simulation only. These numbers say nothing about a real robot or camera.
- The estimator assumes a red 4 cm cube that stays upright.
- The camera is static and exactly calibrated. Lighting, colours and camera pose
  are not randomized.
- One policy from one training seed.
- The ROS 2 loop runs in lock step, one simulation step per action. Real-time
  behaviour was not tested.

## License

MIT, see `LICENSE`. The robot and gripper models in `assets/` come from MuJoCo
Menagerie and keep their own BSD licenses (see `assets/README.md`).

**Keywords:** UR5e, reinforcement learning, PPO, domain randomization,
sim-to-real, pick and place, robotic manipulation, RGB-D perception, MuJoCo,
ONNX, ROS 2 Jazzy.
