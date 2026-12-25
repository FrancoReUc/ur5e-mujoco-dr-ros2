import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ur5e_mujoco.onnx_policy import OnnxPolicy

ROOT = Path(__file__).resolve().parents[1]


def load_export():
    spec = importlib.util.spec_from_file_location("export_onnx_script", ROOT / "scripts" / "export_onnx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def export():
    return load_export()


@pytest.fixture(scope="module")
def exported(export):
    """The exported file, or the same graph built in memory from the checkpoint."""
    if export.OUTPUT.exists():
        return export.OUTPUT
    if not export.CHECKPOINT.exists():
        pytest.skip("neither the ONNX export nor the checkpoint is available")
    model, normalize = export.load_policy(export.CHECKPOINT, "ppo", "cpu")
    return export.build_model(model, normalize.__self__).SerializeToString()


def test_output_shape_and_clipping(exported):
    policy = OnnxPolicy(exported)
    assert policy.obs_dim == 40
    batch = np.random.default_rng(0).normal(0, 100, (64, 40))
    actions = policy(batch)
    assert actions.shape == (64, 5) and actions.dtype == np.float32
    assert np.abs(actions).max() <= 1.0
    single = policy(batch[0])
    assert single.shape == (5,)
    np.testing.assert_allclose(single, actions[0], atol=1e-6)


def test_parity_with_sb3(export, exported):
    if not export.CHECKPOINT.exists():
        pytest.skip("checkpoint not available")
    model, normalize = export.load_policy(export.CHECKPOINT, "ppo", "cpu")
    policy = OnnxPolicy(exported)
    observations = export.random_observations(normalize.__self__, 100)
    reference = np.array([model.predict(normalize(o), deterministic=True)[0] for o in observations])
    np.testing.assert_allclose(np.array([policy(o) for o in observations]), reference, rtol=0, atol=1e-5)


def test_inference_module_does_not_import_torch_or_sb3():
    code = ("import sys, ur5e_mujoco.onnx_policy; "
            "bad = [m for m in ('torch', 'stable_baselines3') if m in sys.modules]; "
            "sys.exit(f'imported {bad}' if bad else 0)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
