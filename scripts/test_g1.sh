#!/usr/bin/env bash
# Run the offline G1 regression tests with the release interpreter.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
root=$(pwd -P)
python="$root/.venv_sim/bin/python"
[[ -x "$python" ]] || { echo "Run bash scripts/g1.sh --bundle PATH first." >&2; exit 2; }
cache="$root/cache/g1_local"
export HOME="$cache/home" XDG_CACHE_HOME="$cache/xdg" HF_HOME="$cache/hf"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$root:$root/src:$root/evaluation:$root/evaluation/runners:$root/whole_body_controller:$root/whole_body_controller/external_dependencies/unitree_sdk2_python"
export HB_PYTHON="$python" HB_ROLLOUT_WRAPPER=env
unset PYTHONHOME VIRTUAL_ENV HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH
unset HB_OFFLINE HB_PREVIEW_FIRST_FRAME HB_HUB_RELEASE_ONLY
mkdir -p "$HOME" "$XDG_CACHE_HOME"
for file in scripts/{test_g1,install_groot,install_psi0,install_fastwam,g1,install_g1_pair}.sh; do
    bash -n "$file"
done
"$python" -B -m unittest \
    evaluation.test_policy_selection evaluation.test_reporting evaluation.test_eval_queue evaluation.test_sonic_startup \
    evaluation.task_dr.test_dr_runtime evaluation.a10_dr.test_explicit_policy \
    evaluation.task_suites.test_explicit_policy evaluation.runners.test_b7_hamper_frame \
    evaluation.test_offline_prepare tests.framework.test_g1_bundle evaluation.test_a2_preview \
    evaluation.test_groot evaluation.test_psi0 evaluation.test_fastwam evaluation.policy.ODEMLP.test_g1 evaluation.test_g1_models \
    evaluation.test_g1_release evaluation.task_suites.test_g1_previews evaluation.task_suites.b1.test_checkpoints \
    evaluation.task_suites.parcel.test_release
"$python" -B scripts/g1_cases.py
