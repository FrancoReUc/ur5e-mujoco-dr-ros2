#!/usr/bin/env python
"""Export a PPO checkpoint and its VecNormalize statistics to one ONNX file, then verify it.

The graph is: (obs - mean) / sqrt(var + eps) in float64, clip to clip_obs,
actor MLP, mean action, clip to the action space (as SB3 ``predict`` does).
Parity against SB3 and CPU latency go to a JSON report. One process, CPU.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime  # noqa: E402
import torch  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from ur5e_mujoco import UR5ePickPlaceEnv  # noqa: E402
from ur5e_mujoco.onnx_policy import OnnxPolicy  # noqa: E402
from ur5e_mujoco.perception import RGBDObservationWrapper  # noqa: E402
from ur5e_mujoco.rl import load_policy  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "dr_v4_s0" / "latest.zip"
OUTPUT = ROOT / "outputs" / "onnx" / "dr_v4_s0_latest.onnx"
OPSET = 17
TOLERANCE = 1e-5


def build_model(model, vecnormalize) -> onnx.ModelProto:
    """Self-contained ONNX graph of the deterministic actor, raw observation in, action out."""
    policy = model.policy
    if policy.squash_output:
        raise ValueError("squashed policies are not supported")
    rms, obs_dim = vecnormalize.obs_rms, model.observation_space.shape[0]
    initializers, nodes = [], []

    def constant(name: str, value) -> str:
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(op: str, inputs: list[str], output: str, **attributes) -> str:
        nodes.append(helper.make_node(op, inputs, [output], **attributes))
        return output

    x = node("Cast", ["obs"], "obs_double", to=TensorProto.DOUBLE)
    x = node("Sub", [x, constant("obs_mean", rms.mean.astype(np.float64))], "centred")
    x = node("Div", [x, constant("obs_std", np.sqrt(rms.var + vecnormalize.epsilon).astype(np.float64))], "scaled")
    limit = float(vecnormalize.clip_obs)
    x = node("Clip", [x, constant("obs_low", np.float64(-limit)), constant("obs_high", np.float64(limit))],
             "clipped")
    x = node("Cast", [x], "normalized", to=TensorProto.FLOAT)
    layers = [*policy.mlp_extractor.policy_net, policy.action_net]
    for i, layer in enumerate(layers):
        if isinstance(layer, torch.nn.Linear):
            weight = constant(f"weight_{i}", layer.weight.detach().cpu().numpy())
            bias = constant(f"bias_{i}", layer.bias.detach().cpu().numpy())
            x = node("Gemm", [x, weight, bias], f"linear_{i}", transB=1)
        elif isinstance(layer, torch.nn.Tanh):
            x = node("Tanh", [x], f"tanh_{i}")
        else:
            raise ValueError(f"unsupported layer {layer}")
    low, high = model.action_space.low, model.action_space.high
    if np.ptp(low) or np.ptp(high):
        raise ValueError("per-dimension action bounds are not supported")
    node("Clip", [x, constant("act_low", np.float32(low[0])), constant("act_high", np.float32(high[0]))], "action")

    graph = helper.make_graph(
        nodes, "ur5e_actor", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", obs_dim])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", len(low)])], initializers)
    proto = helper.make_model(graph, producer_name="ur5e_mujoco", opset_imports=[helper.make_opsetid("", OPSET)],
                              ir_version=8)
    onnx.checker.check_model(proto)
    return proto


def rollout_observations(model, normalize, count: int) -> np.ndarray:
    """Observations seen by the policy in closed-loop RGB-D episodes, both configs."""
    out = []
    for config, share in (("baseline", count // 2), ("dr", count - count // 2)):
        env = RGBDObservationWrapper(UR5ePickPlaceEnv(ROOT / "configs" / f"{config}.yaml"))
        collected, seed = 0, 20_000
        while collected < share:
            obs, done = env.reset(seed=seed)[0], False
            while not done and collected < share:
                out.append(obs)
                collected += 1
                obs, _, terminated, truncated, _ = env.step(model.predict(normalize(obs), deterministic=True)[0])
                done = terminated or truncated
            seed += 1
        env.close()
    return np.array(out, np.float32)


def random_observations(vecnormalize, count: int) -> np.ndarray:
    """Gaussian around the training statistics, wide enough in places to hit both clips."""
    rng = np.random.default_rng(0)
    rms = vecnormalize.obs_rms
    scale = rng.choice([1.0, 3.0, 30.0], (count, 1), p=[0.5, 0.3, 0.2])
    return (rms.mean + scale * np.sqrt(rms.var + vecnormalize.epsilon) * rng.standard_normal(
        (count, len(rms.mean)))).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=ROOT / "outputs" / "m5_onnx_export.json")
    parser.add_argument("--latency-calls", type=int, default=10_000)
    args = parser.parse_args()
    args.checkpoint, args.output = args.checkpoint.resolve(), args.output.resolve()

    torch.set_num_threads(1)
    model, normalize = load_policy(args.checkpoint, "ppo", "cpu")
    if normalize is None:
        raise SystemExit("missing VecNormalize statistics beside the checkpoint")
    vecnormalize = normalize.__self__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build_model(model, vecnormalize), args.output)

    policy = OnnxPolicy(args.output)
    sets = {"random": random_observations(vecnormalize, 250),
            "rgbd_closed_loop": rollout_observations(model, normalize, 250)}
    parity = {}
    for name, observations in sets.items():
        # one at a time, exactly as both pipelines call the policy
        reference = np.array([model.predict(normalize(o), deterministic=True)[0] for o in observations])
        actions = np.array([policy(o) for o in observations])
        parity[name] = {"observations": len(observations),
                        "max_abs_diff": float(np.abs(actions - reference).max()),
                        "clipped_action_fraction": float((np.abs(reference) == 1.0).mean())}
    worst = max(p["max_abs_diff"] for p in parity.values())

    samples = sets["rgbd_closed_loop"]
    times = np.empty(args.latency_calls)
    for i in range(args.latency_calls):
        obs = samples[i % len(samples)]
        start = time.perf_counter()
        policy(obs)
        times[i] = time.perf_counter() - start
    report = {
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "onnx": str(args.output.relative_to(ROOT)) if args.output.is_relative_to(ROOT) else args.output.name,
        "normalization": "inside the graph (VecNormalize mean/var, clip_obs)",
        "opset": OPSET,
        "size_bytes": {"onnx": args.output.stat().st_size},
        "parity_vs_sb3_deterministic": {**parity, "max_abs_diff": worst, "tolerance": TOLERANCE,
                                        "passed": bool(worst < TOLERANCE)},
        "latency_ms_batch1": {"calls": args.latency_calls, "median": float(1e3 * np.median(times)),
                              "mean": float(1e3 * times.mean()), "p99": float(1e3 * np.percentile(times, 99))},
        "runtime": {"onnxruntime": onnxruntime.__version__, "provider": "CPUExecutionProvider",
                    "intra_op_threads": 1, "machine": platform.machine()},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not worst < TOLERANCE:
        raise SystemExit("parity check failed")


if __name__ == "__main__":
    main()
