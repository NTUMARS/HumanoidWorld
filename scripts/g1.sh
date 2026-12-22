#!/usr/bin/env bash
# G1 from a release checkout and one local asset snapshot.
#   --download [DIR]  download the asset library (assets/ of the main branch) to DIR (default ../hw-assets), then install it
#   --bundle DIR      install from a local copy of the asset library already on disk
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
bundle=
download=
inventory=(--base-only)
wheels=()
while (($#)); do
    case "$1" in
        --with-extras) inventory=(); shift ;;
        --download)
            if [[ -n "${2:-}" && "${2:-}" != -* ]]; then download=$2; shift 2
            else download="$root/../hw-assets"; shift; fi ;;
        --bundle)
            [[ -d "${2:-}" ]] || { echo 'Pass a local snapshot directory to --bundle' >&2; exit 2; }
            bundle=$(cd -- "$2" && pwd -P)
            shift 2 ;;
        --wheelhouse)
            [[ -d "${2:-}" ]] || { echo 'Pass a local Python package directory to --wheelhouse' >&2; exit 2; }
            wheels=(--wheelhouse "$(cd -- "$2" && pwd -P)")
            shift 2 ;;
        --) shift; break ;;
        *) break ;;
    esac
done
if [[ -n "$bundle$download" ]]; then
    # An extended snapshot can carry the Python packages and some system libraries.
    source=${bundle:-$download}
    if (( ! ${#wheels[@]} )) && [[ -d "$source/wheels" ]]; then
        wheels=(--wheelhouse "$source/wheels")
    fi
    (
        libraries="$source/cache/g1_sources/ubuntu2204-x86_64"
        if [[ -d "$libraries" ]]; then export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$libraries"; fi
        exec bash "$root/scripts/install_g1_pair.sh" --check-tools "${wheels[@]}"
    )
fi
if [[ -n "$download" ]]; then
    # Before the cache variables below. The asset library is public: no Hugging Face token is needed.
    repo=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["repository"]["id"])' \
        "$root/evaluation/assets/humanoidworld.layout.json")
    mkdir -p -- "$download"
    echo "Downloading $repo (main) to $download"
    if command -v hf >/dev/null; then
        hf download "$repo" --repo-type dataset --include 'assets/*' --local-dir "$download"
    elif python3 -c 'import huggingface_hub' 2>/dev/null; then
        python3 -c 'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=["assets/*"])' \
            "$repo" "$download"
    elif command -v uvx >/dev/null; then
        uvx --from huggingface_hub hf download "$repo" --repo-type dataset --include 'assets/*' --local-dir "$download"
    else
        echo 'Install the Hugging Face CLI first: pip install -U huggingface_hub' >&2; exit 2
    fi
    bundle=$(cd -- "$download" && pwd -P)
fi
# Keep vendor caches in this checkout. The wrapper never needs a Hub token.
cache="$root/cache/g1_local"
export HOME="$cache/home" XDG_CACHE_HOME="$cache/xdg" HF_HOME="$cache/hf"
export TMPDIR="$cache/tmp" UV_CACHE_DIR="$cache/uv" PIP_CACHE_DIR="$cache/pip"
export TORCH_HOME="$cache/torch" TORCH_EXTENSIONS_DIR="$cache/torch-extensions"
export TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda" WARP_CACHE_PATH="$cache/warp"
export MPLCONFIGDIR="$cache/matplotlib" NUMBA_CACHE_DIR="$cache/numba"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"
export HB_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HB_ROLLOUT_WRAPPER="${HB_ROLLOUT_WRAPPER:-env}"
# Leave room for cold engine builds and start B7's controller after scene setup.
# Neither setting changes the simulation budget or scoring thresholds.
export HB_SONIC_STARTUP_TIMEOUT_S="${HB_SONIC_STARTUP_TIMEOUT_S:-600}"
export HB_EARLY_SONIC="${HB_EARLY_SONIC:-0}"
export HF_HUB_DISABLE_TELEMETRY=1 GIT_TERMINAL_PROMPT=0
unset HF_TOKEN HF_TOKEN_PATH HUGGING_FACE_HUB_TOKEN PYTHONHOME PYTHONPATH VIRTUAL_ENV
unset A30_START_DATASET A30_KOSMO_DIR A8_KOSMO_DIR HB_KOSMO_DIR HB_POLICY_SERVER_DIR
if [[ -n "$bundle" ]]; then
    if [[ -f "$bundle/g1-bundle.json" ]]; then inventory=(); fi
    python3 -B "$root/scripts/g1_bundle.py" install --bundle "$bundle" --root "$root" "${inventory[@]}"
    if [[ ! -f "$bundle/g1-bundle.json" ]]; then
        python3 -B "$root/infra/assets/install_runtime_assets.py" --offline
    fi
    bash "$root/scripts/install_g1_pair.sh" "${wheels[@]}"
    # Task files the library leaves out because they follow exactly from its environments and scans.
    "$root/.venv_sim/bin/python" -B "$root/scripts/g1_derive.py"
elif ((${#wheels[@]})); then
    echo "Use --wheelhouse together with --bundle" >&2
    exit 2
fi
export HB_PYTHON="$root/.venv_sim/bin/python" HB_BASELINES_PYTHON="$root/.venvs/baselines/bin/python"
export HB_ENV_BASELINES="$HB_BASELINES_PYTHON"
unset HB_INITIAL_SCENE_ARCHIVE
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export ISAACLAB_CHECKOUT="$root/upstream/IsaacLab"
export CYCLONEDDS_HOME="$root/whole_body_controller/runtime/cyclonedds"
native="$root/cache/g1_sources/ubuntu2204-x86_64"
if [[ -d "$native" ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$native"
fi
[[ -x "$HB_PYTHON" ]] || { echo 'First run scripts/g1.sh --download (or --bundle PATH with a local copy of the asset library).' >&2; exit 2; }
if ! (($#)); then set -- --check --all; fi
exec "$HB_PYTHON" -B "$root/evaluation/run.py" --robot g1 --offline "$@"
