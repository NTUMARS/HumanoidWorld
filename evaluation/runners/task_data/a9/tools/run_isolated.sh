#!/usr/bin/env bash
# One a9 tool that starts SONIC, in its own loopback-only network namespace with the environment scripts/hb.sh gives a
# smoke (the simulation interpreter, PYTHONPATH, CycloneDDS, one USD work thread):
#   bash evaluation/runners/task_data/a9/tools/run_isolated.sh <tool.py> [arguments]
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
python="${HB_PYTHON:-${ROOT_DIR}/.venv_sim/bin/python}"
wbc="${ROOT_DIR}/whole_body_controller"
export HB_SIM_PYTHON="${python}" PXR_WORK_THREAD_LIMIT=1 CYCLONEDDS_HOME="${wbc}/runtime/cyclonedds"
export PYTHONPATH="${ROOT_DIR}/src:${wbc}:${wbc}/external_dependencies/unitree_sdk2_python"
cd "${ROOT_DIR}"
if unshare --user --map-root-user --net true 2>/dev/null; then
  exec unshare --user --map-root-user --net bash -c 'ip link set lo up && exec "$@"' hb-netns "${python}" "$@"
fi
exec bwrap --dev-bind / / --unshare-net -- "${python}" "$@"
