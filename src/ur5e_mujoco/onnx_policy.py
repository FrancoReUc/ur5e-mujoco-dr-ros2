"""Deterministic policy inference with onnxruntime on the CPU; no PyTorch or Stable-Baselines3.

The ONNX graph (see ``scripts/export_onnx.py``) takes the raw 40-dim state
observation and contains the VecNormalize statistics and the action clipping.
"""

from pathlib import Path

import numpy as np
import onnxruntime


class OnnxPolicy:
    def __init__(self, model: str | Path | bytes, threads: int = 1):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(
            model if isinstance(model, bytes) else str(model), options, providers=["CPUExecutionProvider"])
        self._input = self.session.get_inputs()[0]
        self.obs_dim = self._input.shape[-1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Action in [-1, 1] for one observation ``(40,)`` or a batch ``(N, 40)``."""
        obs = np.asarray(obs, np.float32)
        action = self.session.run(None, {self._input.name: np.atleast_2d(obs)})[0]
        return action[0] if obs.ndim == 1 else action
