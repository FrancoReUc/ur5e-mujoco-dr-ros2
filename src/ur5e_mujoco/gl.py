"""Select a headless OpenGL backend. Must run before ``mujoco`` is imported."""

import os
import subprocess
import sys

_PROBE = "import mujoco; c = mujoco.GLContext(8, 8); c.make_current(); c.free()"


def select_gl_backend() -> str:
    """Honour ``MUJOCO_GL`` if set; otherwise use EGL, falling back to OSMesa."""
    if "MUJOCO_GL" not in os.environ:
        for backend in ("egl", "osmesa"):
            env = {**os.environ, "MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend}
            if subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True).returncode == 0:
                os.environ["MUJOCO_GL"] = backend
                break
        else:
            os.environ["MUJOCO_GL"] = "egl"  # let MuJoCo report the real error
    return os.environ["MUJOCO_GL"]
