#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-3.12}"
if [[ ! -x .venv_newton312/bin/python ]]; then
    uv venv --python "${python_bin}" .venv_newton312
fi

uv pip install --python .venv_newton312/bin/python \
    "newton==1.5.1" \
    "warp-lang==1.17.0" \
    "mujoco==3.11.0" \
    "mujoco-warp==3.11.0" \
    "imgui-bundle==1.92.900" \
    "PyOpenGL==3.1.10" \
    "opencv-python==4.11.0.86" \
    "pyzmq==27.2.0" \
    "msgpack==1.2.2" \
    "msgpack-numpy==0.4.8" \
    scipy pyyaml tyro trimesh pyglet
uv pip install --python .venv_newton312/bin/python --no-deps -e gear_sonic
uv pip install --python .venv_newton312/bin/python --no-deps \
    -e external_dependencies/unitree_sdk2_python
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$repo_root/runtime/cyclonedds}"
uv pip install --python .venv_newton312/bin/python 'cyclonedds==0.10.2'

# Newton's pyglet viewer can load libGL before PyOpenGL on NVIDIA/X11 and then
# crash in glCreateShader. Preload PyOpenGL for every interpreter invocation,
# including `python -m newton.examples ...`.
.venv_newton312/bin/python - <<'PY'
from pathlib import Path
import sysconfig

site_packages = Path(sysconfig.get_paths()["purelib"])
(site_packages / "00_newton_pyopengl_preload.pth").write_text("import OpenGL.GL\n")
PY

.venv_newton312/bin/python - <<'PY'
from importlib import import_module

for module in ("gear_sonic", "unitree_sdk2py", "cyclonedds", "newton", "warp", "mujoco",
               "tkinter", "cv2", "zmq", "msgpack", "msgpack_numpy", "OpenGL.GL"):
    import_module(module)
print("Controller dependency imports passed")
PY

echo "Newton 1.5.1 environment installed at ${repo_root}/.venv_newton312"
