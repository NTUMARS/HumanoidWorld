#!/usr/bin/env bash
# Pure replay of a recorded a9 episode (tools/token_replay.py) in its own loopback-only network namespace, with the
# environment scripts/hb.sh gives a smoke: the simulation interpreter, PYTHONPATH, CycloneDDS, one USD work thread.
#   bash evaluation/runners/task_data/a9/tools/replay.sh <source episode dir> [--output DIR]
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
python="${HB_PYTHON:-${ROOT_DIR}/.venv_sim/bin/python}"
wbc="${ROOT_DIR}/whole_body_controller"
export HB_SIM_PYTHON="${python}" PXR_WORK_THREAD_LIMIT=1 CYCLONEDDS_HOME="${wbc}/runtime/cyclonedds"
export PYTHONPATH="${ROOT_DIR}/src:${wbc}:${wbc}/external_dependencies/unitree_sdk2_python"
cd "${ROOT_DIR}"
if unshare --user --map-root-user --net true 2>/dev/null; then
  exec unshare --user --map-root-user --net bash -c 'ip link set lo up && exec "$@"' hb-netns \
    "${python}" evaluation/runners/task_data/a9/tools/token_replay.py "$@"
fi
exec bwrap --dev-bind / / --unshare-net -- "${python}" evaluation/runners/task_data/a9/tools/token_replay.py "$@"
