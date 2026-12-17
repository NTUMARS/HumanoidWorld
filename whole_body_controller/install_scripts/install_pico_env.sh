#!/usr/bin/env bash
# Keep the Python 3.10 PICO SDK overlay beside the delivered controller runtime.
set -euo pipefail

delivery_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "$delivery_root/.." && pwd)"
env_dir="$delivery_root/.venv_pico310"
env_python="$env_dir/bin/python"

usage() {
    echo "Usage: PICO_SDK_PYTHON=/path/to/sdk/python bash whole_body_controller/install_scripts/install_pico_env.sh [--check]" >&2
    echo "The SDK interpreter must be Python 3.10 with Torch, Pinocchio and xrobotoolkit_sdk." >&2
}

check_env() {
    if [[ ! -x "$env_python" ]]; then
        echo "PICO environment missing: $env_python" >&2
        exit 2
    fi
    (cd "$delivery_root" && \
        PYTHONPATH="$repo_root/src:$delivery_root:$delivery_root/external_dependencies/unitree_sdk2_python" \
        PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        CYCLONEDDS_HOME="$delivery_root/runtime/cyclonedds" \
            timeout 25s "$env_python" -u -m humanoid_newton.teleop.pico_worker --check)
}

if [[ $# -gt 1 ]]; then usage; exit 2; fi
if [[ $# -eq 1 ]]; then
    if [[ "$1" != --check ]]; then usage; exit 2; fi
    check_env
    exit 0
fi

sdk_python="${PICO_SDK_PYTHON:-}"
if [[ ! -x "$sdk_python" ]]; then usage; exit 2; fi
"$sdk_python" - <<'PY'
import importlib.util
import sys

if sys.version_info[:2] != (3, 10):
    raise SystemExit(f"PICO SDK Python 3.10 required, found {sys.version}")
for module in ("xrobotoolkit_sdk", "pinocchio", "torch", "scipy"):
    if importlib.util.find_spec(module) is None:
        raise SystemExit(f"PICO SDK interpreter is missing {module}")
PY
command -v uv >/dev/null || { echo "uv is required" >&2; exit 2; }
if [[ -e "$env_dir" && ! -x "$env_python" ]]; then
    echo "Incomplete PICO environment at $env_dir; inspect it before retrying" >&2
    exit 2
fi
if [[ ! -x "$env_python" ]]; then
    uv venv --python "$sdk_python" --system-site-packages "$env_dir"
fi
CYCLONEDDS_HOME="$delivery_root/runtime/cyclonedds" \
    uv pip install --no-cache --python "$env_python" --no-deps \
    'msgpack==1.1.1' 'cyclonedds==0.10.2'
check_env
echo "PICO SDK overlay ready: $env_python"
