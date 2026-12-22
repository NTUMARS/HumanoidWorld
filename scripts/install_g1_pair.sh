#!/usr/bin/env bash
# Linux x86_64. Run after scripts/g1_bundle.py install has restored the HF files.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/install_g1_pair.sh [--wheelhouse DIR] [--check | --check-tools]
  Default         Restore the pinned Isaac Lab checkout locally. Use uv's
                  configured index (PyPI by default) and PyTorch CUDA 12.8.
  --wheelhouse    Use only this local directory of wheels, including transitive
                  and build dependencies (pip, wheel, setuptools >=70,<82 ...).
                  Include the real NVIDIA ovrtx wheel, not its PyPI stub.
  --check         Verify the checkout and all three environments without installing.
  --check-tools   Check the setup tools, system libraries and dependency lists
                  before downloading or restoring assets.
Requires git, uv and the restored Python 3.12 runtime. A fresh build uses
patch, tar and GCC for the CycloneDDS source distribution. The wheelhouse
can supply a compiled CycloneDDS wheel. This command does not download assets.
HELP
}
die() { printf 'G1 setup: %s\n' "$*" >&2; exit 2; }

check=0
check_tools=0
wheelhouse=
while (($#)); do
    case "$1" in
        --check) check=1; shift ;;
        --check-tools) check_tools=1; shift ;;
        --wheelhouse)
            [[ -d "${2:-}" ]] || die "--wheelhouse requires a local directory"
            wheelhouse=$(cd -- "$2" && pwd -P)
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "Unknown option $1" ;;
    esac
done
((check + check_tools <= 1)) || die "Choose either --check or --check-tools"

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"
controller="$root/whole_body_controller"
runtime="$controller/runtime/python/bin/python"
isaac="$root/upstream/IsaacLab"
commit=43b1d3d36ce4f669e2682bf16c5aba2f307dd4d7
pack="$root/cache/g1_sources/isaac.pack"
digest=d3f338ebf2781d109e90922408071ac87fff2fbf48dab82c987b04fdc6b7b875
export CYCLONEDDS_HOME="$controller/runtime/cyclonedds"
native="$root/cache/g1_sources/ubuntu2204-x86_64"
if [[ -d "$native" ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$native"
fi

# Reject an incomplete host or code checkout before downloading or copying the assets.
# Collect every problem first, so one run shows all that is missing.
if ((check_tools)); then
    [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "Use Linux x86-64 for G1"
    ((BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3))) || die "Use Bash 4.3 or later"
    problems=()
    missing=()
    tools=(python3 git uv sha256sum patch tar ldd)
    if [[ -z "$wheelhouse" ]]; then tools+=(gcc); fi
    for tool in "${tools[@]}"; do
        command -v "$tool" >/dev/null || missing+=("$tool")
    done
    ((${#missing[@]} == 0)) || problems+=("Missing installation tools: ${missing[*]}")
    if command -v python3 >/dev/null; then
        python3 -I -B -c 'import sys; sys.exit(sys.version_info < (3, 10))' || problems+=("Use Python 3.10 or later for bootstrap")
        python3 -I -B - <<'PY' || problems+=("The NVIDIA OVRTX wheel requires glibc 2.35 or later")
import os
version = os.confstr("CS_GNU_LIBC_VERSION") or ""
raise SystemExit(not version.startswith("glibc ") or tuple(map(int, version.split()[1].split("."))) < (2, 35))
PY
        # Libraries that the controller, OpenCV and OVRTX link to and that no Python package provides.
        libraries=$(python3 -I -B - <<'PY'
import ctypes
missing = []
for name in ("libXft.so.2", "libfontconfig.so.1", "libX11.so.6", "libXext.so.6", "libXt.so.6", "libSM.so.6",
             "libICE.so.6", "libGL.so.1", "libGLX.so.0", "libOpenGL.so.0", "libgthread-2.0.so.0", "libvulkan.so.1"):
    try:
        ctypes.CDLL(name)
    except OSError:
        missing.append(name)
print(*missing)
PY
        )
        if [[ -n "$libraries" && -n "$wheelhouse" ]]; then
            echo "Warning: missing system libraries: $libraries. Supply them before the simulator starts." >&2
        elif [[ -n "$libraries" ]]; then
            problems+=("Missing system libraries: $libraries")
        fi
        # The GPU is only needed to run, so an installation without one gets a warning.
        driver=$(python3 -I -B - <<'PY'
import ctypes
try:
    cuda, version = ctypes.CDLL("libcuda.so.1"), ctypes.c_int()
    if cuda.cuDriverGetVersion(ctypes.byref(version)):
        print("The NVIDIA driver did not report its CUDA version")
    elif version.value < 13000:
        print(f"The NVIDIA driver supports CUDA {version.value // 1000}.{version.value % 1000 // 10}. SONIC needs CUDA 13")
except OSError:
    print("No NVIDIA driver found (libcuda.so.1)")
PY
        )
        [[ -z "$driver" ]] || echo "Warning: $driver. The installation can continue, but rollouts will not run." >&2
    fi
    if ((${#problems[@]})); then
        printf 'G1 setup: %s\n' "${problems[@]}" >&2
        printf '%s\n' >&2 \
            'Nothing was downloaded or installed. On Ubuntu 22.04, install the requirements with' \
            '  sudo apt-get install git git-lfs gcc patch python3-pip vulkan-tools libvulkan1 libgl1 libopengl0 libegl1 \' \
            '    libglib2.0-0 libfontconfig1 libxft2 libxss1 libxext6 libxt6 libsm6 libice6' \
            '  pip install -U uv huggingface_hub' \
            'then run the same command again. Without root access, put the libraries on LD_LIBRARY_PATH. See TESTING.md'
        exit 2
    fi
    for file in infra/newton/requirements_{g1_controller,sim_env}.txt evaluation/policy/envs/baselines.txt; do
        [[ -s "$file" ]] || die "Missing dependencies at $file. Restore the release checkout"
    done
    echo "G1 setup tools, system libraries and dependency lists found. See TESTING.md for GPU requirements."
    exit 0
fi

# Use checkout-local defaults on shared machines. Respect explicit cache paths,
# proxies and online mirrors. Keep imports independent of the caller's venv.
cache="$root/cache/g1_install"
export TMPDIR="${TMPDIR:-$cache/tmp}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-$cache/xdg}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$cache/uv}" PIP_CACHE_DIR="${PIP_CACHE_DIR:-$cache/pip}"
if [[ -z ${HOME:-} || $HOME == /root || $HOME == /root/ ]]; then
    export HOME="$cache/home"
    mkdir -p -- "$HOME"
fi
mkdir -p -- "$TMPDIR"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
unset GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export PYTHONNOUSERSITE=1 UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
export GIT_LFS_SKIP_SMUDGE=1 GIT_NO_LAZY_FETCH=1
export GIT_ALLOW_PROTOCOL=file GIT_TERMINAL_PROMPT=0 GIT_DEFAULT_HASH=sha1
cuda_index=https://download.pytorch.org/whl/cu128
packages=()
sim_options=()
cuda=(--default-index "$cuda_index")
policy_sources=(--index "$cuda_index" --index-strategy unsafe-best-match)
if [[ -n "$wheelhouse" ]]; then
    unset UV_INDEX UV_DEFAULT_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL UV_CONFIG_FILE UV_FIND_LINKS
    unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL
    export UV_OFFLINE=1 UV_NO_CONFIG=1 UV_NO_CACHE=1
    export PIP_NO_INDEX=1 PIP_FIND_LINKS="$wheelhouse" PIP_CONFIG_FILE=/dev/null
    packages=(--no-index --find-links "$wheelhouse")
    # The ovrtx sdist is a downloader that contacts NVIDIA outside uv.
    sim_options=(--only-binary ovrtx)
    cuda=("${packages[@]}")
    policy_sources=("${packages[@]}")
elif [[ -n ${PIP_INDEX_URL:-} && -z ${UV_DEFAULT_INDEX:-} && -z ${UV_INDEX_URL:-} ]]; then
    export UV_DEFAULT_INDEX="$PIP_INDEX_URL"
fi
if ((check)); then export UV_OFFLINE=1; fi

for tool in git uv sha256sum; do command -v "$tool" >/dev/null || die "Missing $tool"; done
[[ -x "$runtime" && -d "$CYCLONEDDS_HOME" ]] || die "Restore the G1 runtime with scripts/g1_bundle.py install first"
"$runtime" -I -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else "Expected the delivered Python 3.12")'

# Only this script's staging directories may be cleaned after a failed build.
staging=
build=
cleanup() {
    if [[ -n "$staging" ]]; then rm -rf -- "$staging"; fi
    if [[ -n "$build" ]]; then rm -rf -- "$build"; fi
}
trap cleanup EXIT

verify_isaac() {
    [[ -e "$1/.git" ]] || die "Missing Isaac Lab checkout at $1"
    [[ $(git -C "$1" rev-parse --verify HEAD) == "$commit" ]] || die "Expected Isaac Lab $commit at $1"
    git -C "$1" fsck --no-progress --no-dangling
    git -C "$1" diff --quiet HEAD -- || die "Tracked changes in $1. Preserve them before reinstalling."
}
if [[ -e "$isaac" || -L "$isaac" ]]; then
    verify_isaac "$isaac"
else
    ((check == 0)) || die "Missing $isaac"
    mkdir -p -- "$root/upstream"
    staging=$(mktemp -d "$root/upstream/.IsaacLab.XXXXXXXX")
    git init -q --template= "$staging"
    if [[ -f "$pack" ]]; then
        actual=$(sha256sum < "$pack")
        [[ ${actual%% *} == "$digest" ]] || die "Isaac Lab pack SHA-256 mismatch"
        git -C "$staging" index-pack --stdin < "$pack"
        printf '%s\n' "$commit" > "$staging/.git/shallow"
    else
        [[ -z "$wheelhouse" ]] || die "Offline setup needs $pack or the pinned Isaac Lab checkout"
        GIT_ALLOW_PROTOCOL=https git -C "$staging" fetch --no-tags --depth=1 \
            https://github.com/isaac-sim/IsaacLab.git "$commit"
    fi
    git -C "$staging" -c submodule.recurse=false checkout -q --detach "$commit"
    verify_isaac "$staging"
    mv -T -- "$staging" "$isaac"
    staging=
fi
echo "Isaac Lab verified at $commit"

# Convert the three requirements files to plain pins. The only embedded index is
# supplied explicitly above so it never reaches uv in wheelhouse mode.
read_pins() {
    local -n result=$1
    local line
    result=()
    while IFS= read -r line || [[ -n "$line" ]]; do
        line=${line%$'\r'}
        [[ -z "$line" || "$line" == "#"* || "$line" == "--extra-index-url $cuda_index" ]] && continue
        [[ "$line" =~ ^[[:alnum:]_.-]+==[[:alnum:]_.+-]+$ ]] || die "Expected only exact package pins in $2"
        result+=("$line")
    done < "$2"
    ((${#result[@]})) || die "No pins found in $2"
}
read_pins controller_pins "$root/infra/newton/requirements_g1_controller.txt"
read_pins sim_pins "$root/infra/newton/requirements_sim_env.txt"
read_pins policy_pins "$root/evaluation/policy/envs/baselines.txt"
sim_torch='torch==2.11.0+cu128'

verify_packages() {
    "$python" -I - "$role" "$@" <<'PY' || return 1
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys

role, *pins = sys.argv[1:]
for pin in pins:
    name, expected = pin.split("==")
    actual = version(name)
    if actual != expected:
        raise SystemExit(f"{role}: expected {pin}, found {actual}")
if role == "controller":
    for name in ("OpenGL.GL", "gear_sonic", "unitree_sdk2py", "cyclonedds", "newton",
                 "warp", "mujoco", "tkinter", "cv2", "zmq", "msgpack", "msgpack_numpy"):
        import_module(name)
if role == "simulation":
    from cyclonedds.internal import DDS
    expected = Path("whole_body_controller/runtime/cyclonedds/lib/libddsc.so")
    actual = Path(DDS._dll_handle._name).resolve()
    if not actual.is_relative_to(Path("whole_body_controller").resolve()) or not actual.samefile(expected):
        raise SystemExit(f"Expected {expected}, loaded {actual}")
    for package, source in (("isaaclab", "upstream/IsaacLab/source/isaaclab"),
                            ("isaaclab_newton", "upstream/IsaacLab/source/isaaclab_newton"),
                            ("humanoid_newton", "src")):
        spec = find_spec(package)
        if not spec or not any(Path(p).resolve().is_relative_to(Path(source).resolve())
                               for p in spec.submodule_search_locations or ()):
            raise SystemExit(f"Expected {package} from {source}")
if role == "policy":
    import torch, torchvision, yaml, numpy, diffusers, av, cv2
PY
    case "$role" in
        simulation) ISAACLAB_CHECKOUT="$isaac" bash infra/newton/install_sim_env.sh --packages-check ;;
        policy) uv pip check --python "$python" ;;
    esac
}

install_controller() {
    uv pip install --python "$python" --no-sources "${packages[@]}" \
        "${controller_pins[@]}"
    # Match the controller's install_newton_sim.sh. The optional training
    # stack in gear_sonic uses different pins and is not a controller dependency.
    uv pip install --python "$python" --no-sources "${packages[@]}" --no-deps \
        -e "$controller/gear_sonic" -e "$controller/external_dependencies/unitree_sdk2_python"
    "$python" -I - <<'PY'
from pathlib import Path
import sysconfig
(Path(sysconfig.get_paths()["purelib"]) / "00_newton_pyopengl_preload.pth").write_text("import OpenGL.GL\n")
PY
}

install_simulation() {
    build=$(mktemp -d "$root/.venv_sim/g1-build.XXXXXXXX")
    mkdir "$build/adapter"
    git -C "$isaac" archive "$commit:source/isaaclab_ov" | tar -x -C "$build/adapter"
    patch --quiet --batch --fuzz=0 -d "$build/adapter" -p1 < infra/newton/isaaclab_ov_051.patch
    uv build --python "$python" --no-sources "${packages[@]}" \
        --wheel --out-dir "$build/wheels" "$build/adapter"
    uv pip install --python "$python" "${cuda[@]}" "$sim_torch"
    uv pip install --python "$python" --no-sources "${packages[@]}" "${sim_options[@]}" --find-links "$build/wheels" \
        "${sim_pins[@]}" "$sim_torch" -e "$isaac/source/isaaclab" \
        -e "$isaac/source/isaaclab_newton" -e "$root[data]"
}

install_policy() {
    uv pip install --python "$python" --no-sources "${policy_sources[@]}" "${policy_pins[@]}"
}

ensure_env() {
    local role=$1 env_dir=$2 python="$2/bin/python"
    shift 2
    if [[ ! -x "$python" ]]; then
        ((check == 0)) || die "Missing $python"
        [[ ! -e "$env_dir" && ! -L "$env_dir" ]] || die "Inspect incomplete environment at $env_dir before retrying"
        uv venv --python "$runtime" "$env_dir"
    fi
    "$python" -I - "$runtime" "$env_dir" <<'PY'
from pathlib import Path
import sys
runtime, env = map(Path, sys.argv[1:])
if (sys.version_info[:2] != (3, 12) or not env.samefile(sys.prefix)
        or sys.prefix == sys.base_prefix or not runtime.samefile(sys._base_executable)):
    raise SystemExit(f"Expected a Python 3.12 virtual environment at {env} based on {runtime}")
PY
    if ((check)); then
        verify_packages "$@"
    elif ! verify_packages "$@" >/dev/null 2>&1; then
        "install_$role"
        verify_packages "$@"
    fi
    echo "Verified $role environment at $env_dir"
}

ensure_env controller "$controller/.venv_newton312" "${controller_pins[@]}"
bash "$controller/run.sh" check
ensure_env simulation "$root/.venv_sim" "${sim_pins[@]}" "$sim_torch"
ensure_env policy "$root/.venvs/baselines" "${policy_pins[@]}"
