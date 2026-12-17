#!/usr/bin/env bash
# Optional G1 Psi0 inference environment, separate from the simulator and baselines.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/install_psi0.sh [--offline | --check]
Default    Clone the pinned Psi0 source and install inference packages with uv.
--offline  Use an existing checkout and cached uv packages only.
--check    Inspect the installed environment without installing anything.
HB_ENV_PSI0 may point to an existing Python interpreter. Its packages are never
changed. Task weights and the shared VLM metadata are installed separately.
See evaluation/policy/PSI0/README.md.
HELP
}
die() { printf 'Psi0 setup: %s\n' "$*" >&2; exit 2; }
mode=online
case "${1:-}" in
    --check) mode=check ;;
    --offline) mode=offline ;;
    --help|-h) usage; exit 0 ;;
    '') ;;
    *) usage >&2; exit 2 ;;
esac
(( $# <= 1 )) || { usage >&2; exit 2; }

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_dir="$root/upstream/Psi0-cda3fdf"
commit=cda3fdfafe47cb6fa75400d013de1bd36e3cea05
cache="$root/cache/psi0"
venv="$root/.venvs/psi0"
python="${HB_ENV_PSI0:-$venv/bin/python}"
if [[ $python != /* ]]; then python="$PWD/$python"; fi
cd -- "$root"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export HOME="$cache/home" XDG_CACHE_HOME="$cache/xdg" TMPDIR="$cache/tmp"
export UV_CACHE_DIR="$cache/uv" UV_PYTHON_INSTALL_DIR="$cache/uv-python" PIP_CACHE_DIR="$cache/pip"
export HF_HOME="$cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
[[ $mode == check ]] || mkdir -p -- "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"
if [[ $mode != online ]]; then export UV_OFFLINE=1 GIT_NO_LAZY_FETCH=1; fi

if [[ -n "${HB_ENV_PSI0:-}" && ! -x "$python" ]]; then die "Invalid HB_ENV_PSI0: $python"; fi
if [[ ! -d "$source_dir" && $mode == online ]]; then
    # An externally prepared environment may already contain the pinned Psi0 package.
    if [[ -z "${HB_ENV_PSI0:-}" ]] || ! "$python" -I -B -c 'import importlib.util as u, sys; sys.exit(u.find_spec("psi") is None)'; then
        command -v git >/dev/null || die "Missing git"
        mkdir -p -- "$root/upstream"
        staging=$(mktemp -d "$root/upstream/.psi0-XXXXXXXX")
        git clone --no-checkout --depth=1 https://github.com/physical-superintelligence-lab/Psi0.git "$staging"
        git -C "$staging" fetch --no-tags --depth=1 origin "$commit"
        git -C "$staging" checkout --detach "$commit"
        mv -T -- "$staging" "$source_dir"
    fi
fi
if [[ -d "$source_dir" ]]; then
    [[ -d "$source_dir/.git" && $(git -C "$source_dir" rev-parse HEAD) == "$commit" ]] ||
        die "Expected the pinned Psi0 checkout at $source_dir"
    git -C "$source_dir" diff --quiet HEAD -- src/psi || die "Modified Psi0 source in $source_dir"
    [[ -f "$source_dir/src/psi/models/psi0.py" ]] || die "Incomplete Psi0 source"
elif [[ -z "${HB_ENV_PSI0:-}" ]]; then
    die "Missing Psi0 source. Run setup online first or supply HB_ENV_PSI0 with an installed copy."
fi

if [[ -z "${HB_ENV_PSI0:-}" && $mode != check ]]; then
    command -v uv >/dev/null || die "Missing uv"
    if [[ ! -x "$python" ]]; then
        [[ ! -e "$venv" ]] || die "Incomplete environment at $venv. Preserve or repair it before continuing."
        uv venv --python 3.11 "$venv"
    fi
    uv pip install --python "$python" --torch-backend "${HB_PSI0_TORCH_BACKEND:-cu128}" \
        torch==2.7.0 torchvision==0.22.0 numpy==1.26.4 transformers==4.57.1 diffusers==0.37.0 \
        safetensors==0.6.2 accelerate==1.7.0 qwen-vl-utils==0.0.14 pydantic==2.10.6 tyro==0.9.32 \
        'huggingface-hub>=0.34,<1' av==16.0.1 pillow einops==0.8.1 tqdm==4.67.1
fi
[[ -x "$python" ]] || die "Missing Psi0 interpreter at $python"
"$python" -I -B - "$source_dir/src" <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys
source = Path(sys.argv[1])
if source.is_dir():
    sys.path.insert(0, str(source))
for name in ('psi', 'torch', 'torchvision', 'transformers', 'diffusers', 'safetensors', 'qwen_vl_utils',
             'PIL', 'numpy', 'pydantic', 'tyro', 'av', 'accelerate'):
    if find_spec(name) is None:
        raise SystemExit(f'Missing Psi0 dependency: {name}')
for name, expected in (('torch', '2.7.0'), ('torchvision', '0.22.0'), ('transformers', '4.57.1'),
                       ('diffusers', '0.37.0')):
    found = version(name).split('+')[0]
    if found != expected:
        raise SystemExit(f'Expected {name} {expected}, found {found}')
print(f'Psi0 environment checked at {sys.executable}. Checkpoint files and inference are separate checks.')
PY
