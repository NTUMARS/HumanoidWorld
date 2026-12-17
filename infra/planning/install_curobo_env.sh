#!/usr/bin/env bash
# Build only the registered optional arm-planner environment; never generate robot/scene assets.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
requirements="$repo_root/infra/planning/requirements_curobo_env.txt"
curobo_version="0.0.post1.dev63"
check_only=0
case "${1:-}" in
    --check) check_only=1 ;;
    -h|--help)
        echo "Usage: bash infra/planning/install_curobo_env.sh [--check]"
        echo "Requires Python 3.10 and the registered CUDA 12.4 toolkit for setup."
        echo "--check verifies the existing source, packages and import without a CUDA worker."
        exit 0 ;;
    '') ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo "Expected at most --check" >&2; exit 2; }
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 2; }
command -v git >/dev/null || { echo "git is required" >&2; exit 2; }

settings="$(python3 - "$repo_root" "$check_only" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
profile = json.loads((root / 'configs/planning/g1_inspire_curobo.json').read_text())
lock = json.loads((root / 'versions/upstream.json').read_text())
source = root / profile['source_directory']
simple = root / 'upstream/SIMPLE'
submodule = source.relative_to(simple).as_posix()
revision = profile['source_commit']
if lock['submodule_gitlinks'].get(submodule) != revision:
    raise SystemExit('cuRobo profile differs from the pinned SIMPLE submodule manifest')
if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
    raise SystemExit('cuRobo requires a full pinned source commit')
python = root / profile['python']
if sys.argv[2] == '1':
    python = Path(os.environ.get('HB_CUROBO_PYTHON', python))
    source = Path(os.environ.get('HB_CUROBO_SOURCE', source))
for value in (python, source, revision, profile['cuda_home'], simple,
              lock['simple']['repository'], lock['simple']['commit'], submodule):
    value = str(value)
    if '\n' in value or '\r' in value:
        raise SystemExit('Invalid newline in the planner configuration')
    print(value)
PY
)"
mapfile -t values <<< "$settings"
env_python="${values[0]}"
source_dir="${values[1]}"
source_commit="${values[2]}"
cuda_home="${values[3]}"
simple_root="${values[4]}"
simple_repository="${values[5]}"
simple_commit="${values[6]}"
submodule_path="${values[7]}"

check_source() {
    [[ -e "$source_dir/.git" ]] || { echo "Pinned cuRobo source missing: $source_dir" >&2; return 1; }
    local actual
    actual="$(git -C "$source_dir" rev-parse HEAD)"
    [[ "$actual" == "$source_commit" ]] || {
        echo "cuRobo source must be $source_commit; found $actual. Existing checkout preserved." >&2; return 1;
    }
    [[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]] || {
        echo "cuRobo source has local edits; existing checkout preserved: $source_dir" >&2; return 1;
    }
}

check_environment() {
    [[ -x "$env_python" ]] || { echo "cuRobo environment missing: $env_python" >&2; return 1; }
    check_source || return 1
    PYTHONPATH= PYTHONHOME= "$env_python" -I - "$requirements" "$source_dir" "$curobo_version" <<'PY'
import importlib.util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

if sys.version_info[:2] != (3, 10):
    raise SystemExit(f'cuRobo requires Python 3.10; found {sys.version}')
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line or line.startswith('#'):
        continue
    name, expected = line.split('==', 1)
    try:
        actual = version(name)
    except PackageNotFoundError:
        raise SystemExit(f'Missing cuRobo dependency: {name}=={expected}')
    if actual != expected:
        raise SystemExit(f'cuRobo {name}: expected {expected}, found {actual}')
if version('nvidia_curobo') != sys.argv[3]:
    raise SystemExit('cuRobo package metadata differs from the recorded source build')
import torch
import warp
import curobo

if torch.cuda.is_initialized():
    raise SystemExit('CPU import check unexpectedly initialized CUDA')
source = Path(sys.argv[2]).resolve() / 'src'
if not Path(curobo.__file__).resolve().is_relative_to(source):
    raise SystemExit(f'cuRobo import is outside the registered source: {curobo.__file__}')
for module in ('kinematics_fused_cu', 'geom_cu', 'lbfgs_step_cu', 'line_search_cu', 'tensor_step_cu'):
    if importlib.util.find_spec('curobo.curobolib.' + module) is None:
        raise SystemExit(f'Missing compiled cuRobo extension: {module}')
print('cuRobo CPU check passed: Python 3.10, Torch 2.5.1+cu124, Warp 1.10.1, pinned source and compiled extensions; no GPU motion tested')
PY
}

if [[ "$check_only" == 1 ]]; then
    check_environment
    exit 0
fi
if [[ -e "$(dirname "$(dirname "$env_python")")" ]]; then
    if check_environment; then
        echo "Existing cuRobo environment matches; no reinstall."
        exit 0
    fi
    echo "Existing cuRobo environment was preserved; inspect it before rebuilding." >&2
    exit 2
fi
command -v uv >/dev/null || { echo "uv is required for cuRobo setup" >&2; exit 2; }
[[ -x "$cuda_home/bin/nvcc" && -f "$cuda_home/include/cuda_runtime.h" ]] || {
    echo "Registered CUDA toolkit missing: $cuda_home. Install CUDA 12.4 before cuRobo setup." >&2; exit 2;
}
"$cuda_home/bin/nvcc" --version | grep -q 'release 12\.4' || {
    echo "cuRobo setup requires the registered CUDA 12.4 compiler: $cuda_home" >&2; exit 2;
}
command -v "${CXX:-c++}" >/dev/null || { echo "A C++ compiler is required for cuRobo setup" >&2; exit 2; }
if [[ -e "$source_dir/.git" ]]; then
    check_source
elif [[ -e "$source_dir" && -n "$(ls -A "$source_dir")" ]]; then
    echo "Existing non-Git cuRobo directory preserved: $source_dir" >&2; exit 2
fi
build_python="${CUROBO_BUILD_PYTHON:-}"
if [[ -z "$build_python" ]]; then
    build_python="$(UV_PYTHON_DOWNLOADS=never uv python find --no-cache --no-project 3.10)" || {
        echo "Python 3.10 is required before setup; install it with uv python install 3.10.19." >&2; exit 2;
    }
fi
"$build_python" -I -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'

if [[ ! -e "$source_dir/.git" ]]; then
    if [[ -e "$simple_root/.git" ]]; then
        [[ "$(git -C "$simple_root" rev-parse HEAD)" == "$simple_commit" ]] || {
            echo "Existing SIMPLE checkout differs from $simple_commit; preserved unchanged." >&2; exit 2;
        }
    else
        [[ ! -e "$simple_root" ]] || { echo "Existing SIMPLE directory preserved: $simple_root" >&2; exit 2; }
        mkdir -p "$(dirname "$simple_root")"
        GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout "$simple_repository" "$simple_root"
        git -C "$simple_root" fetch --depth=1 origin "$simple_commit"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$simple_root" checkout --detach "$simple_commit"
    fi
    [[ "$(git -C "$simple_root" ls-tree HEAD -- "$submodule_path" | awk '{print $3}')" == "$source_commit" ]] || {
        echo "Pinned SIMPLE checkout has a different cuRobo gitlink" >&2; exit 2;
    }
    GIT_LFS_SKIP_SMUDGE=1 git -C "$simple_root" submodule update --init --depth=1 -- "$submodule_path"
fi
check_source

guard_python="$repo_root/.venv_sim/bin/python"
if [[ ! -x "$guard_python" ]]; then guard_python="$(command -v python3)"; fi
PYTHONPATH="$repo_root/src" "$guard_python" - <<'PY'
from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block
if real_robot_block('cuRobo setup'):
    raise SystemExit(EXIT_REAL_ROBOT)
PY

env_dir="$(dirname "$(dirname "$env_python")")"
UV_PYTHON_DOWNLOADS=never uv venv --no-cache --python "$build_python" "$env_dir"
export UV_CACHE_DIR="$env_dir/.install_cache" UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
uv pip install --python "$env_python" --index-url https://download.pytorch.org/whl/cu124 'torch==2.5.1+cu124'
uv pip install --python "$env_python" --no-deps -r "$requirements"
CUDA_HOME="$cuda_home" SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO="$curobo_version" \
    uv pip install --python "$env_python" --no-build-isolation --no-deps -e "$source_dir"
uv pip check --no-cache --python "$env_python"
check_environment
echo "Registered cuRobo environment ready; validate one planner run separately before claiming GPU success."
