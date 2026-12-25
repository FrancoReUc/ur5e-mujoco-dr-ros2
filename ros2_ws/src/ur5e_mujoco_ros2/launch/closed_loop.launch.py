"""Closed loop: MuJoCo sim node and RGB-D ONNX policy node. Stops after the last episode.

Relative paths are resolved against the repository root.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGUMENTS = {
    "config": ("configs/baseline.yaml", "environment config (configs/baseline.yaml or configs/dr.yaml)"),
    "seed": ("20000", "seed of the first episode; episode i uses seed + i"),
    "episodes": ("5", "number of episodes"),
    "onnx": ("outputs/onnx/dr_v4_s0_latest.onnx", "exported policy"),
    "results_path": ("", "optional JSON file for outcomes, actions and timing"),
}


def generate_launch_description():
    value = LaunchConfiguration
    sim = Node(package="ur5e_mujoco_ros2", executable="mujoco_sim_node", output="screen", parameters=[{
        "config": ParameterValue(value("config"), value_type=str),
        "seed": ParameterValue(value("seed"), value_type=int),
        "episodes": ParameterValue(value("episodes"), value_type=int),
        "results_path": ParameterValue(value("results_path"), value_type=str),
    }])
    policy = Node(package="ur5e_mujoco_ros2", executable="rgbd_policy_node", output="screen", parameters=[{
        "onnx": ParameterValue(value("onnx"), value_type=str),
    }])
    stop = [RegisterEventHandler(OnProcessExit(target_action=node, on_exit=[EmitEvent(event=Shutdown())]))
            for node in (sim, policy)]
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=default, description=text)
          for name, (default, text) in ARGUMENTS.items()),
        SetEnvironmentVariable("PYTHONNOUSERSITE", "1"),
        SetEnvironmentVariable("MUJOCO_GL", "egl"),
        SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
        policy, sim, *stop,
    ])
