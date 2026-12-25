#!/usr/bin/env python
"""End-to-end test of the ROS 2 closed loop, compared with the in-process RGB-D pipeline.

Run with the conda env's Python after ``colcon build``. The two ROS 2 nodes are
started with ``ros2 launch`` in a clean system environment, one config after the
other, with policy inference on the CPU. The same seeds then run in this
process (``eval_rgbd.py`` logic) with the SB3 checkpoint and with the ONNX file,
and once more with ONNX under the ROS Python. The last one has the nodes' numpy
(system 1.26, conda env 2.x), so it isolates the effect of the ROS transport.
Writes ``outputs/m5_ros2_e2e.json``. With ``--skip-reference`` only the ROS 2
nodes run (for example 100 episodes per config); the SB3 checkpoint is not loaded.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROS_WORKER = "--ros-python-reference"  # this file re-run by /usr/bin/python3
if ROS_WORKER in sys.argv:
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "ur5e_mujoco_ros2"))
    from ur5e_mujoco_ros2 import bootstrap

    bootstrap.setup()

import numpy as np  # noqa: E402

from ur5e_mujoco import UR5ePickPlaceEnv  # noqa: E402
from ur5e_mujoco.onnx_policy import OnnxPolicy  # noqa: E402
from ur5e_mujoco.perception import RGBDObservationWrapper  # noqa: E402

CONFIGS = {"nominal": "configs/baseline.yaml", "dr_perturbed": "configs/dr.yaml"}
ONNX = ROOT / "outputs" / "onnx" / "dr_v4_s0_latest.onnx"
CHECKPOINT = ROOT / "checkpoints" / "dr_v4_s0" / "latest.zip"
SETUP = ROOT / "ros2_ws" / "install" / "setup.bash"
SCRATCH = ROOT / ".cache" / "ros2_e2e"
EXPECTED_TOPICS = ("/front_rgbd/image_raw", "/front_rgbd/depth/image_raw", "/front_rgbd/camera_info",
                   "/ur5e/proprio", "/ur5e/action", "/joint_states", "/ur5e/episode_status", "/tf_static")
NODE_PATTERN = "lib/ur5e_mujoco_ros2/|ur5e_mujoco_ros2 closed_loop"
OUTCOME = ("seed", "success", "grasp", "lift", "length")


def ros_environment() -> dict:
    """A clean environment: nothing from the conda env leaks into the ROS processes."""
    return {
        "HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1", "MUJOCO_GL": os.environ["MUJOCO_GL"], "OMP_NUM_THREADS": "1",
        "ROS_DOMAIN_ID": "77", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "ROS_HOME": str(SCRATCH / "ros"), "ROS_LOG_DIR": str(SCRATCH / "log"), "TMPDIR": str(SCRATCH),
    }


def ros_command(command: str) -> list[str]:
    return ["bash", "-c", f'source /opt/ros/jazzy/setup.bash && source "{SETUP}" && exec {command}']


def node_processes() -> list[str]:
    result = subprocess.run(["pgrep", "-af", NODE_PATTERN], capture_output=True, text=True)
    return result.stdout.splitlines()


def stop(process: subprocess.Popen) -> None:
    """Interrupt the launch process group, then kill whatever is left of it."""
    for sig, wait in ((signal.SIGINT, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(wait)
        except subprocess.TimeoutExpired:
            continue


def run_ros(config: str, seed: int, episodes: int, timeout: float) -> tuple[dict, dict]:
    """One launch of both nodes; returns the sim node's results and the observed topics."""
    results = SCRATCH / "results.json"
    results.unlink(missing_ok=True)
    launch = (f"ros2 launch ur5e_mujoco_ros2 closed_loop.launch.py config:={config} seed:={seed} "
              f'episodes:={episodes} onnx:={ONNX.relative_to(ROOT)} results_path:="{results}"')
    topics: dict[str, str] = {}
    with (SCRATCH / "launch.log").open("w") as log:
        process = subprocess.Popen(ros_command(launch), env=ros_environment(), cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while process.poll() is None and time.monotonic() < deadline:
                if not set(EXPECTED_TOPICS) <= set(topics):
                    listing = subprocess.run(ros_command("ros2 topic list -t --no-daemon --spin-time 2"),
                                             env=ros_environment(), capture_output=True, text=True, timeout=60)
                    for line in listing.stdout.splitlines():
                        name, _, kind = line.partition(" ")
                        topics[name] = kind.strip("[]")
                else:
                    time.sleep(0.5)
        finally:
            stop(process)
    if not results.exists():
        raise SystemExit(f"ROS 2 run failed:\n{(SCRATCH / 'launch.log').read_text()[-4000:]}")
    return json.loads(results.read_text()), topics


def run_in_process(policy, config: str, seed: int, episodes: int) -> list[dict]:
    """``eval_rgbd.py`` loop: wrapper and policy in one process, with the actions kept."""
    env = RGBDObservationWrapper(UR5ePickPlaceEnv(ROOT / config))
    records = []
    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        done, grasp, lift, actions = False, False, False, []
        while not done:
            action = policy(obs)
            actions.append(np.asarray(action, np.float32))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            grasp |= info["is_grasped"]
            lift |= info["has_lifted"]
        records.append({"seed": seed + episode, "success": bool(info["is_success"]), "grasp": bool(grasp),
                        "lift": bool(lift), "length": len(actions), "actions": np.array(actions)})
    env.close()
    return records


def run_in_ros_python(config: str, seed: int, episodes: int) -> list[dict]:
    """``run_in_process`` with the ONNX policy under the interpreter the nodes use."""
    out = SCRATCH / "reference.json"
    worker = f'/usr/bin/python3 "{Path(__file__).resolve()}" {ROS_WORKER} "{out}" {config} {seed} {episodes}'
    subprocess.run(["bash", "-c", f"source /opt/ros/jazzy/setup.bash && exec {worker}"],
                   env=ros_environment(), cwd=ROOT, check=True, timeout=600)
    return json.loads(out.read_text())


def ros_python_worker(out: str, config: str, seed: str, episodes: str) -> None:
    records = run_in_process(OnnxPolicy(ONNX), config, int(seed), int(episodes))
    for record in records:
        record["actions"] = record["actions"].tolist()
    Path(out).write_text(json.dumps(records))


def outcomes(records: list[dict]) -> list[dict]:
    return [{key: r[key] for key in OUTCOME} for r in records]


def compare(ros: list[dict], reference: list[dict]) -> dict:
    """Outcome agreement and per-step action differences.

    Actions are mostly saturated, so once two trajectories part the largest
    difference is near 2; the first step that differs by more than 1e-3 tells when.
    """
    diffs = []
    for a, b in zip(ros, reference):
        n = min(len(a["actions"]), len(b["actions"]))
        diffs.append(np.abs(np.array(a["actions"][:n], np.float32) - np.array(b["actions"][:n], np.float32)).max(axis=1))
    return {
        "identical_outcomes": sum(a == b for a, b in zip(outcomes(ros), outcomes(reference))),
        "episodes": len(ros),
        "max_abs_action_diff": float(max(d.max() for d in diffs)),
        "first_step_differing_over_1e-3": [int(np.argmax(d > 1e-3)) if (d > 1e-3).any() else None for d in diffs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per config")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "m5_ros2_e2e.json")
    parser.add_argument("--skip-reference", action="store_true",
                        help="only run the ROS 2 nodes; skip the in-process SB3/ONNX comparison runs")
    args = parser.parse_args()
    if not SETUP.exists():
        raise SystemExit("build first: cd ros2_ws && source /opt/ros/jazzy/setup.bash && "
                         "colcon build --symlink-install")
    for path in ((ONNX,) if args.skip_reference else (ONNX, CHECKPOINT)):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    if node_processes():
        raise SystemExit(f"nodes from an earlier run are still alive: {node_processes()}")

    policies = {}
    if not args.skip_reference:
        from ur5e_mujoco.rl import load_policy  # SB3: conda env only

        model, normalize = load_policy(CHECKPOINT, "ppo", "cpu")
        onnx_policy = OnnxPolicy(ONNX)
        policies = {"in_process_sb3": lambda obs: model.predict(normalize(obs), deterministic=True)[0],
                    "in_process_onnx": onnx_policy}
    report = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)), "onnx": str(ONNX.relative_to(ROOT)),
        "episodes_per_config": args.episodes, "seed": args.seed,
        "reference_runs": "skipped" if args.skip_reference else "in-process SB3, in-process ONNX, ONNX under ROS Python",
        "processes": "mujoco_sim_node and rgbd_policy_node via ros2 launch; lock step; ONNX on CPU",
        "results": {},
    }
    SCRATCH.mkdir(parents=True, exist_ok=True)
    try:
        for label, config in CONFIGS.items():
            ros, topics = run_ros(config, args.seed, args.episodes, args.timeout)
            missing = sorted(set(EXPECTED_TOPICS) - set(topics))
            if missing:
                raise SystemExit(f"topics not seen: {missing}")
            report["topics"] = dict(sorted(topics.items()))
            entry = {
                "config": config,
                "ros2": {"episodes": outcomes(ros["episodes"]),
                         "successes": sum(r["success"] for r in ros["episodes"]),
                         "control_loop_hz": ros["loop_hz"], "steps": ros["steps"], "wall_s": ros["wall_s"],
                         "latency_ms_per_step": ros["latency_ms"], "first_step_ms": ros["first_step_ms"],
                         "retransmits": ros["retransmits"], "stalls_over_100ms": ros["stalls_over_100ms"]},
            }
            for name, policy in policies.items():
                reference = run_in_process(policy, config, args.seed, args.episodes)
                entry[name] = {"episodes": outcomes(reference),
                               "successes": sum(r["success"] for r in reference),
                               "agreement_with_ros2": compare(ros["episodes"], reference)}
            if not args.skip_reference:
                reference = run_in_ros_python(config, args.seed, args.episodes)
                entry["in_process_onnx_ros_python"] = {
                    "episodes": outcomes(reference), "successes": sum(r["success"] for r in reference),
                    "agreement_with_ros2": compare(ros["episodes"], reference)}
            report["results"][label] = entry
            print(label, json.dumps({k: v["successes"] for k, v in entry.items() if k != "config"}),
                  f"{ros['loop_hz']:.1f} Hz", flush=True)
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    left = node_processes()
    report["processes_left_after_shutdown"] = left
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if left:
        raise SystemExit(f"processes still running: {left}")


if __name__ == "__main__":
    if ROS_WORKER in sys.argv:
        ros_python_worker(*sys.argv[sys.argv.index(ROS_WORKER) + 1:])
    else:
        main()
