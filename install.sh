#!/usr/bin/env bash
# Idempotent workstation setup: one controller env, one scene env, selected assets.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config_file="${BENCHMARK_ENV_CONFIG:-$repo_root/infra/env/project.env}"
if [[ -f "$config_file" ]]; then
    # This is an explicitly user-owned local shell configuration file.
    source "$config_file"
fi

usage() {
    echo "Usage: bash install.sh [--scene ID ... | --all-scenes] [--task ID ...] [--with-pico] [--with-curobo] [--policy-env NAME ...] [--reuse-from CHECKOUT] [--check] [--offline]" >&2
}

declare -a scenes=() reuse_roots=() install_tasks=() policy_envs=()
all_scenes=0
with_pico=0
with_curobo=0
check_only=0
offline=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            scenes+=("$2"); shift 2 ;;
        --task)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            install_tasks+=("$2"); shift 2 ;;
        --policy-env)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            policy_envs+=("$2"); shift 2 ;;
        --all-scenes) all_scenes=1; shift ;;
        --with-pico) with_pico=1; shift ;;
        --with-curobo) with_curobo=1; shift ;;
        --reuse-from)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            reuse_roots+=("$2"); shift 2 ;;
        --check) check_only=1; shift ;;
        --offline) offline=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
done
if [[ "$all_scenes" == 1 && ${#scenes[@]} -gt 0 ]]; then
    echo "Use --all-scenes or --scene, not both" >&2; exit 2
fi
# A12's room and objects are pinned by the evaluation asset lock; A11 uses its own pinned HF inputs.
a12_only=0
a11_only=0
if [[ "$all_scenes" == 0 && ${#scenes[@]} -eq 0 && ${#install_tasks[@]} -eq 1 && "${install_tasks[0]:-}" == a12 ]]; then
    a12_only=1
elif [[ "$all_scenes" == 0 && ${#scenes[@]} -eq 0 && ${#install_tasks[@]} -eq 1 && "${install_tasks[0]:-}" == a11 ]]; then
    a11_only=1
else
if [[ "$all_scenes" == 0 && ${#scenes[@]} -eq 0 ]]; then
    read -r -a scenes <<< "${BENCHMARK_DEFAULT_SCENES:-eai_room_fridge_001}"
fi
if [[ ${#scenes[@]} -eq 0 && "$all_scenes" == 0 ]]; then
    echo "No scenes selected" >&2; exit 2
fi

# Resolve selection before creating environments or fetching any dependencies.
command -v python3 >/dev/null || { echo "python3 is required to validate the scene manifest" >&2; exit 2; }
python3 - "$repo_root" "$all_scenes" "${scenes[@]}" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from infra.assets.install_scene_assets import load_manifest, selected_files

try:
    manifest = load_manifest(root / "assets/distribution.json")
    scenes = sorted(manifest["scenes"]) if sys.argv[2] == "1" else sys.argv[3:]
    names = selected_files(manifest, scenes)
except (OSError, ValueError) as error:
    raise SystemExit(f"Scene manifest validation failed: {error}")
print(f"Selected pinned scenes: {', '.join(scenes)} ({len(names)} asset files)")
PY

fi

if [[ "$check_only" == 0 && "$offline" == 0 ]]; then
    for tool in uv git; do
        command -v "$tool" >/dev/null || { echo "$tool is required for online installation" >&2; exit 2; }
    done
fi

# The manifest restores the delivered runtime in place without a Git LFS download.
runtime_installer="$repo_root/infra/assets/install_runtime_assets.py"
runtime_args=(--manifest "$repo_root/assets/runtime_distribution.json")
if [[ "$a11_only" == 1 ]]; then
    runtime_installer="$repo_root/evaluation/task_suites/a11/assets.py"
    runtime_args=(--runtime-only)
fi
for checkout in "${reuse_roots[@]}"; do runtime_args+=(--reuse-from "$checkout"); done
if [[ "$check_only" == 1 ]]; then runtime_args+=(--check); fi
if [[ "$offline" == 1 ]]; then runtime_args+=(--offline); fi
if [[ "$check_only" == 1 || "$offline" == 1 ]] || python3 -c 'import huggingface_hub' >/dev/null 2>&1; then
    python3 "$runtime_installer" "${runtime_args[@]}"
else
    uv run --no-project --with huggingface-hub==1.31.0 --python python3 \
        "$runtime_installer" "${runtime_args[@]}"
fi

delivered_python="$repo_root/whole_body_controller/runtime/python/bin/python"
python3 - "$delivered_python" <<'PY'
import os
from pathlib import Path
import sys

path = Path(sys.argv[1])
try:
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("interpreter is absent or not executable")
    with path.open("rb") as stream:
        if stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("interpreter is still a Git LFS pointer")
except (OSError, ValueError) as error:
    raise SystemExit(f"Delivered Python is not ready after runtime verification: {path}: {error}")
PY

controller_python="$repo_root/whole_body_controller/.venv_newton312/bin/python"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$repo_root/whole_body_controller/runtime/cyclonedds}"
# (re)install when the interpreter is absent or an interrupted install left it without its packages
if [[ ! -x "$controller_python" ]] || ! "$controller_python" -c 'import newton, warp, gear_sonic' >/dev/null 2>&1; then
    if [[ "$check_only" == 1 || "$offline" == 1 ]]; then
        echo "Controller environment missing: $controller_python" >&2; exit 2
    fi
    export PYTHON_BIN="${PYTHON_BIN:-$repo_root/whole_body_controller/runtime/python/bin/python}"
    bash "$repo_root/whole_body_controller/install_scripts/install_newton_sim.sh"
fi
"$controller_python" - <<'PY'
import sys
from importlib.metadata import version

assert sys.version_info[:2] == (3, 12), sys.version
for name, expected in (("newton", "1.5.1"), ("warp-lang", "1.17.0")):
    actual = version(name)
    if actual != expected:
        raise SystemExit(f"Controller {name}: expected {expected}, found {actual}")
import newton  # noqa: F401
import warp  # noqa: F401
import importlib
for module in ("gear_sonic", "unitree_sdk2py", "cyclonedds", "mujoco", "tkinter",
               "cv2", "zmq", "msgpack", "msgpack_numpy"):
    try:
        importlib.import_module(module)
    except ImportError as error:
        raise SystemExit(f"Missing controller dependency {module}: {error}; run whole_body_controller/install_scripts/install_newton_sim.sh")
PY
echo "Controller environment ready: $controller_python"

sim_check="$repo_root/infra/newton/install_sim_env.sh"
isaaclab_root="${ISAACLAB_CHECKOUT:-$repo_root/upstream/IsaacLab}"
if [[ "$check_only" == 1 || "$offline" == 1 ]]; then
    ISAACLAB_CHECKOUT="$isaaclab_root" bash "$sim_check" --packages-check
else
    if [[ ! -e "$isaaclab_root/.git" ]]; then
        ISAACLAB_CHECKOUT="$isaaclab_root" bash "$repo_root/infra/newton/fetch-isaaclab.sh"
    fi
    ISAACLAB_CHECKOUT="$isaaclab_root" bash "$sim_check"
fi

asset_python="$repo_root/.venv_sim/bin/python"
if [[ "$a12_only" == 1 ]]; then
    "$asset_python" - "$repo_root" "$check_only" "$offline" "${reuse_roots[@]}" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from evaluation.hb_eval.assets import install
from humanoid_newton.cli.hb import run_check

print(install(['task:a12'], check_only=sys.argv[2] == '1', offline=sys.argv[3] == '1',
              reuse_from=tuple(map(Path, sys.argv[4:])), root=root))
raise SystemExit(run_check('a12'))
PY
elif [[ "$a11_only" == 1 ]]; then
    act_env="$repo_root/cache/a11-act"
    requirements="$repo_root/evaluation/task_suites/parcel/requirements.txt"
    if [[ "$check_only" == 0 && "$offline" == 0 ]]; then
        if [[ ! -x "$act_env/bin/python" ]]; then
            uv venv --python "$delivered_python" "$act_env"
        fi
        uv pip install --python "$act_env/bin/python" --extra-index-url https://download.pytorch.org/whl/cu128 \
            --index-strategy unsafe-best-match -r "$requirements"
    fi
    "$act_env/bin/python" - "$requirements" <<'PYTHON'
from importlib.metadata import version
from pathlib import Path
import sys

for line in Path(sys.argv[1]).read_text().splitlines():
    if line and not line.startswith("#"):
        package, expected = line.split("==")
        if version(package) != expected:
            raise SystemExit(f"A11 ACT expects {line}")
PYTHON
    if [[ "$offline" == 1 ]]; then export HF_HUB_OFFLINE=1; fi
    (cd "$repo_root" && "$asset_python" -c \
        'import sys; from evaluation.task_suites.a11.assets import install; install(sys.argv[1] == "1")' "$check_only")
else
asset_args=()
if [[ "$all_scenes" == 1 ]]; then
    asset_args+=(--all-scenes)
else
    for scene in "${scenes[@]}"; do asset_args+=(--scene "$scene"); done
fi
for checkout in "${reuse_roots[@]}"; do asset_args+=(--reuse-from "$checkout"); done
if [[ "$check_only" == 1 ]]; then asset_args+=(--check); fi
if [[ "$offline" == 1 ]]; then asset_args+=(--offline); fi
"$asset_python" "$repo_root/infra/assets/install_scene_assets.py" "${asset_args[@]}"

# Scene checks belong after installation and only cover the selected scenes/tasks.
"$asset_python" - "$repo_root" "$all_scenes" "${scenes[@]}" -- "${install_tasks[@]}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from humanoid_newton.env.registry import (list_tasks, load_scene_config, load_task_config,
                                         scene_payload_checks)
from humanoid_newton.cli.hb import print_checks, run_check

manifest = json.loads((root / "assets/distribution.json").read_text())
boundary = sys.argv.index('--')
selected = sorted(manifest["scenes"]) if sys.argv[2] == "1" else sorted(set(sys.argv[3:boundary]))
requested_tasks = sys.argv[boundary+1:]
for task_id in requested_tasks:
    if load_task_config(task_id)["scene"] not in selected:
        raise SystemExit(f"Requested task {task_id} belongs to an unselected scene")
failed = 0
for scene_id in selected:
    definition = load_scene_config(scene_id)
    checks = scene_payload_checks(scene_id, definition)
    print_checks(f"install scene {scene_id}", checks)
    failed += sum(check.status == "fail" for check in checks)
# Only the tasks named with --task: the others' object assets are per-task groups that
# evaluation/run.py --fetch installs (and checks) later, so a fresh clone does not hold them yet.
for task_id in requested_tasks:
    failed += bool(run_check(task_id))
if not requested_tasks:
    print("Task payloads are checked by evaluation/run.py --fetch / --check after their asset groups are fetched")
if failed:
    raise SystemExit("Selected scene/task configuration checks failed")
PY

fi

if [[ "$with_pico" == 1 ]]; then
    if [[ "$check_only" == 1 || "$offline" == 1 ]]; then
        bash "$repo_root/whole_body_controller/install_scripts/install_pico_env.sh" --check
    else
        bash "$repo_root/whole_body_controller/install_scripts/install_pico_env.sh"
    fi
fi
if [[ "$with_curobo" == 1 ]]; then
    if [[ "$check_only" == 1 || "$offline" == 1 ]]; then
        bash "$repo_root/infra/planning/install_curobo_env.sh" --check
    else
        bash "$repo_root/infra/planning/install_curobo_env.sh"
    fi
fi
# Policy environments (evaluation/policy/envs.yaml): .venvs/<name> from the runtime's Python and envs/<name>.txt.
[[ ${#policy_envs[@]} -gt 0 ]] || policy_envs=(baselines)
runtime_python="$repo_root/whole_body_controller/runtime/python/bin/python"
for env_name in "${policy_envs[@]}"; do
    requirements="$repo_root/evaluation/policy/envs/$env_name.txt"
    env_python="$repo_root/.venvs/$env_name/bin/python"
    [[ -f "$requirements" ]] || { echo "Unknown policy environment $env_name (no $requirements)" >&2; exit 2; }
    if [[ "$check_only" == 0 && "$offline" == 0 ]]; then
        [[ -x "$env_python" ]] || uv venv --python "$runtime_python" "$repo_root/.venvs/$env_name"
        uv pip install --python "$env_python" --index-strategy unsafe-best-match -r "$requirements"
    fi
    "$env_python" -c "import torch, yaml, numpy" || { echo "Policy environment $env_name is not ready: $env_python" >&2; exit 1; }
    echo "Policy environment $env_name: $env_python"
done
echo "Selected scene assets and runtime environments are ready."
