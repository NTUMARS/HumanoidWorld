#!/usr/bin/env bash
# Optional G1 FastWAM inference environment, separate from the simulator and baselines.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/install_fastwam.sh [--offline | --check]
Default    Clone the pinned FastWAM source and install inference packages with uv.
--offline  Use an existing checkout and cached uv packages only.
--check    Inspect the installed environment without installing anything.
HB_ENV_FASTWAM may point to an existing Python interpreter. Its packages are
never changed. Task weights and the Wan2.2 VAE are installed separately.
See evaluation/policy/FastWAM/README.md.
HELP
}
die() { printf 'FastWAM setup: %s\n' "$*" >&2; exit 2; }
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
source_dir="$root/upstream/FastWAM"  # shared with training/install.py
commit=7faa71108368fbb3b6885649f112af607427a2d4
cache="$root/cache/fastwam"
venv="$root/.venvs/fastwam"
python="${HB_ENV_FASTWAM:-$venv/bin/python}"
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

if [[ -n "${HB_ENV_FASTWAM:-}" && ! -x "$python" ]]; then die "Invalid HB_ENV_FASTWAM: $python"; fi
if [[ ! -d "$source_dir" && $mode == online ]]; then
    command -v git >/dev/null || die "Missing git"
    mkdir -p -- "$root/upstream"
    staging=$(mktemp -d "$root/upstream/.fastwam-XXXXXXXX")
    git clone --no-checkout --depth=1 https://github.com/yuantianyuan01/FastWAM.git "$staging"
    git -C "$staging" fetch --no-tags --depth=1 origin "$commit"
    git -C "$staging" checkout --detach "$commit"
    mv -T -- "$staging" "$source_dir"
fi
[[ -d "$source_dir/.git" && $(git -C "$source_dir" rev-parse HEAD) == "$commit" ]] ||
    die "Expected the pinned FastWAM checkout at $source_dir"
git -C "$source_dir" diff --quiet HEAD -- src/fastwam || die "Modified FastWAM source in $source_dir"

if [[ -z "${HB_ENV_FASTWAM:-}" && $mode != check ]]; then
    command -v uv >/dev/null || die "Missing uv"
    if [[ ! -x "$python" ]]; then
        [[ ! -e "$venv" ]] || die "Incomplete environment at $venv. Preserve or repair it before continuing."
        uv venv --python 3.11 "$venv"
    fi
    # The versions of the upstream pyproject.toml, without the packages that only training uses.
    uv pip install --python "$python" --torch-backend "${HB_FASTWAM_TORCH_BACKEND:-cu128}" \
        torch==2.7.1 torchvision==0.22.1 accelerate==1.12.0 av==15.1.0 boto3==1.35.99 datasets==4.8.5 einops==0.8.1 \
        gitpython==3.1.45 huggingface-hub==0.29.2 hydra-core==1.3.2 imageio==2.37.0 imageio-ffmpeg==0.6.0 \
        jsonlines==4.0.0 numpy==2.2.6 omegaconf==2.3.0 packaging==25.0 pandas==2.2.3 pillow==12.0.0 \
        pyarrow==24.0.0 regex==2025.11.3 rich==14.2.0 safetensors==0.5.3 termcolor==2.5.0 tqdm==4.68.3 \
        transformers==4.49.0 typing-extensions==4.15.0 ftfy
fi
[[ -x "$python" ]] || die "Missing FastWAM interpreter at $python"
"$python" -I -B - "$source_dir/src" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
try:  # what evaluation/policy/FastWAM/model.py uses
    import hydra.utils, omegaconf, torch, torchvision  # noqa: E401
    import fastwam.runtime, fastwam.models.wan22.fastwam  # noqa: E401
    import fastwam.datasets.lerobot.robot_video_dataset
    import fastwam.datasets.lerobot.processors.fastwam_processor
except ImportError as error:
    raise SystemExit(f'Missing FastWAM dependency: {error}')
print(f'FastWAM environment checked at {sys.executable} (torch {torch.__version__}). '
      'Checkpoint files and inference are separate checks.')
PY
