#!/usr/bin/env bash
# Restore the one project-scene environment without changing the delivered controller.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
env_dir="$repo_root/.venv_sim"
env_python="$env_dir/bin/python"
isaaclab_root="${ISAACLAB_CHECKOUT:-$repo_root/upstream/IsaacLab}"
isaaclab_commit="43b1d3d36ce4f669e2682bf16c5aba2f307dd4d7"

usage() {
    echo "Usage: bash infra/newton/install_sim_env.sh [--check|--packages-check]" >&2
    echo "Installs only $env_dir; PICO uses whole_body_controller/install_scripts/install_pico_env.sh." >&2
}

check_packages() {
    if [[ ! -x "$env_python" ]]; then
        echo "Simulation environment missing: $env_python" >&2
        exit 2
    fi
    "$env_python" - <<'PY' || return 1
import importlib.util
import sys
from importlib.metadata import version

if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"Python 3.12 required, found {sys.version}")
packages = {
    "torch": "2.11.0", "newton": "1.5.1", "warp-lang": "1.16.0",
    "ovrtx": "0.5.1.385782", "ovstage": "0.2.1.385922",
    "isaaclab-ov": "2.1.0+hb.ovrtx051.2",
    "usd-exchange": "2.3.0", "huggingface-hub": "1.31.0",
    "pandas": "3.0.6", "pyarrow": "25.0.1",
    "python-dateutil": "2.9.0.post0", "six": "1.17.0", "tzdata": "2026.4",
}
for package, expected in packages.items():
    actual = version(package)
    if (actual.split("+")[0] if package == "torch" else actual) != expected:
        raise SystemExit(f"{package}: expected {expected}, found {actual}")
for module in ("pxr", "isaaclab", "isaaclab_newton", "isaaclab_ov",
               "av", "cv2", "cyclonedds", "msgpack_numpy", "huggingface_hub", "pandas", "pyarrow"):
    if importlib.util.find_spec(module) is None:
        raise SystemExit(f"Missing simulation module: {module}")
print("Simulation environment package check passed")
PY
    if command -v uv >/dev/null; then
        uv pip check --python "$env_python"
    else
        "$env_python" -m pip check
    fi
}

check_env() {
    check_packages
    (cd "$repo_root" && bash whole_body_controller/run.sh sim --task household_collection --hand inspire --check >/dev/null)
    echo "household_collection configuration check passed"
}

if [[ $# -gt 1 ]]; then usage; exit 2; fi
if [[ $# -eq 1 ]]; then
    case "$1" in
        --check) check_env ;;
        --packages-check) check_packages ;;
        *) usage; exit 2 ;;
    esac
    exit 0
fi

command -v uv >/dev/null || { echo "uv is required" >&2; exit 2; }
if [[ ! -e "$isaaclab_root/.git" ]]; then
    echo "Pinned Isaac Lab checkout missing: $isaaclab_root" >&2
    echo "Run bash infra/newton/fetch-isaaclab.sh first." >&2
    exit 2
fi
actual_commit="$(git -C "$isaaclab_root" rev-parse HEAD)"
if [[ "$actual_commit" != "$isaaclab_commit" ]]; then
    echo "Isaac Lab checkout must be $isaaclab_commit; found $actual_commit" >&2
    exit 2
fi
if [[ -x "$env_python" ]] && check_packages >/dev/null 2>&1; then
    echo "Simulation environment already matches pinned packages; no reinstall: $env_python"
    exit 0
fi
if [[ -e "$env_dir" && ! -x "$env_python" ]]; then
    echo "Incomplete environment already exists at $env_dir; inspect it before retrying" >&2
    exit 2
fi
if [[ ! -x "$env_python" ]]; then
    uv venv --seed --python "$repo_root/whole_body_controller/runtime/python/bin/python" "$env_dir"
fi
"$env_python" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

# Keep retryable downloads inside this environment rather than growing the
# user's shared uv cache. Remove only this installer-owned cache after success.
# Never install into the standalone controller environment, whose Warp and
# Python dependencies differ.
install_cache="$env_dir/.install_cache"
export UV_CACHE_DIR="$install_cache" UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
uv pip install --python "$env_python" \
    --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0'
# Build just the OVRTX adapter from the pinned Git tree. Other environments
# may still import the original editable checkout with its OVStage 0.1 pin.
adapter_build="$(mktemp -d "$env_dir/isaaclab-ov-build.XXXXXXXX")"
trap 'rm -rf -- "$adapter_build"' EXIT
git -C "$isaaclab_root" archive "$isaaclab_commit:source/isaaclab_ov" | tar -x -C "$adapter_build"
patch --quiet --batch --fuzz=0 -d "$adapter_build" -p1 < "$repo_root/infra/newton/isaaclab_ov_051.patch"
uv build --python "$env_python" --no-sources --wheel --out-dir "$env_dir/wheels" "$adapter_build"
CYCLONEDDS_HOME="$repo_root/whole_body_controller/runtime/cyclonedds" \
    uv pip install --python "$env_python" --no-sources --find-links "$env_dir/wheels" \
    -r "$repo_root/infra/newton/requirements_sim_env.txt" \
    -e "$isaaclab_root/source/isaaclab" \
    -e "$isaaclab_root/source/isaaclab_newton"
uv pip install --python "$env_python" -e "$repo_root[data]"
uv pip check --python "$env_python"
check_packages
uv cache clean --cache-dir "$install_cache"
echo "Simulation environment ready: $env_python"
