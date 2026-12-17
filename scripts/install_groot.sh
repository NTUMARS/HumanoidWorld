#!/usr/bin/env bash
# Optional Linux x86-64 environment for the full GR00T N1.7 models.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/install_groot.sh [--offline | --check]
Default: build an isolated Python 3.12 environment from the training project's
         uv.lock and cache the authorized NVIDIA Cosmos-Reason2-2B snapshot.
--offline  Use only an existing runtime checkout, uv cache and Cosmos snapshot.
--check    Inspect the existing interpreter, dependencies and snapshot only.
Set HB_ENV_GROOT to a preinstalled interpreter to leave it unchanged.
Set HF_TOKEN or HF_TOKEN_PATH to a credential with access to the gated model.
Task checkpoints are installed separately. See evaluation/policy/GR00T_N17/README.md.
HELP
}
die() { printf 'GR00T setup: %s\n' "$*" >&2; exit 2; }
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
commit=7aa0bca50f1097f8b17f5c274c98264b72a1419f
runtime="$root/upstream/Isaac-GR00T"
hub="$root/cache/huggingface/hub"
cache="$root/cache/groot"
python="${HB_ENV_GROOT:-$root/.venvs/groot/bin/python}"
if [[ $python != /* ]]; then python="$PWD/$python"; fi
cd -- "$root"

# Preserve token lookup for the authorized Hub call only. Never store the token
# in the checkout or pass it to git, package builds or model code.
token="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
token_file="${HF_TOKEN_PATH:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/token}"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export HOME="$cache/home" XDG_CACHE_HOME="$cache/xdg" TMPDIR="$cache/tmp"
export UV_CACHE_DIR="$cache/uv" UV_PYTHON_INSTALL_DIR="$cache/uv-python" PIP_CACHE_DIR="$cache/pip"
export HF_HOME="$root/cache/huggingface" HF_HUB_CACHE="$hub" HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1
[[ $mode == check ]] || mkdir -p -- "$HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$hub"
if [[ $mode != online ]]; then export UV_OFFLINE=1 HF_HUB_OFFLINE=1; fi

if [[ -z ${HB_ENV_GROOT:-} && $mode != check ]]; then
    for tool in git uv; do command -v "$tool" >/dev/null || die "Missing $tool"; done
    if [[ ! -e $runtime && ! -L $runtime ]]; then
        [[ $mode == online ]] || die "Missing runtime checkout at $runtime"
        mkdir -p -- "$root/upstream"
        tmp=$(mktemp -d "$root/upstream/.groot-XXXXXXXX")
        git init -q --template= "$tmp"
        git -C "$tmp" fetch --no-tags --depth=1 https://github.com/NVIDIA/Isaac-GR00T.git "$commit"
        git -C "$tmp" checkout -q --detach "$commit"
        mv -T -- "$tmp" "$runtime"
    fi
    [[ $(git -C "$runtime" rev-parse HEAD) == "$commit" ]] || die "Expected Isaac-GR00T $commit"
    git -C "$runtime" diff --quiet HEAD -- || die "Preserve local changes in $runtime before setup"
    py="$root/whole_body_controller/runtime/python/bin/python"
    [[ -x $py ]] || py=3.12
    export UV_PROJECT_ENVIRONMENT="$root/.venvs/groot"
    uv sync --project "$runtime" --frozen --no-dev --python "$py"
fi
[[ -x $python ]] || die "Missing Python interpreter at $python"
"$python" -I -B - "$runtime" <<'PY'
from importlib.util import find_spec
from importlib.metadata import version
from pathlib import Path
import sys

if sys.version_info[:2] != (3, 12):
    raise SystemExit("Use CPython 3.12 for the pinned GR00T runtime")
if (Path(sys.argv[1]) / 'gr00t').is_dir():
    sys.path.insert(0, sys.argv[1])
for module in ('gr00t', 'torch', 'albumentations', 'cv2', 'flash_attn', 'huggingface_hub', 'transformers'):
    if find_spec(module) is None:
        raise SystemExit(f'Missing GR00T dependency: {module}')
for name, expected in (('torch', '2.9.0'), ('transformers', '4.57.3'), ('flash-attn', '2.8.3')):
    if version(name).split('+')[0] != expected:
        raise SystemExit(f'Expected {name} {expected}, found {version(name)}')
PY
if [[ $mode == online ]]; then
    # The Python client also reads cached CLI credentials through HF_TOKEN_PATH.
    export HF_TOKEN_PATH="$token_file"
    if [[ -n $token ]]; then export HF_TOKEN="$token"; fi
fi
"$python" -I -B - "$mode" "$hub" <<'PY'
import hashlib
from pathlib import Path
import sys

mode, hub = sys.argv[1], Path(sys.argv[2])
revision = '9ce19a195e423419c349abfc86fd07178b230561'
folder = hub / 'models--nvidia--Cosmos-Reason2-2B' / 'snapshots' / revision
files = ['config.json', 'preprocessor_config.json', 'generation_config.json', 'chat_template.json',
         'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'video_preprocessor_config.json',
         'model.safetensors']
if mode == 'online':
    from huggingface_hub import snapshot_download
    snapshot_download('nvidia/Cosmos-Reason2-2B', revision=revision, cache_dir=str(hub),
                      allow_patterns=files, max_workers=2, token=True)
missing = [name for name in files if not (folder/name).is_file() or not (folder/name).stat().st_size]
if missing:
    raise SystemExit(f'Incomplete Cosmos snapshot at {folder}: {missing}')
with (folder/'model.safetensors').open('rb') as src:
    digest = hashlib.file_digest(src, 'sha256').hexdigest()
if digest != 'fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede':
    raise SystemExit('Cosmos model SHA-256 mismatch')
print(f'GR00T dependencies and Cosmos snapshot verified at {folder}')
PY
