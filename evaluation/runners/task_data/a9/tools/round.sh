#!/usr/bin/env bash
# One a9 collection round, detached from the calling session: `hb collect a9 demo_randomized` (levels L1+L3: the bin's
# place and the robot's start) into data/a9_<tag>/a9/demo_randomized/, the task configuration it ran with copied
# beside it, its log in data/a9_<tag>/collect.log (the last line is DONE when the run has ended).
#   bash evaluation/runners/task_data/a9/tools/round.sh <tag> <first seed> <attempts> [accepted episodes to stop at]
# Read it with: PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/a9_metrics.py data/a9_<tag>/a9/demo_randomized --table
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
tag="$1"
seed="$2"
attempts="$3"
episodes="${4:-$3}"
out="${ROOT_DIR}/data/a9_${tag}"
mkdir -p "${out}"
cp "${ROOT_DIR}/configs/tasks/a9.yaml" "${out}/a9.yaml"
cd "${ROOT_DIR}"
{
  echo "start $(date -Is) tag ${tag} seeds from ${seed}, ${attempts} attempts, stop at ${episodes} accepted"
  bash scripts/hb.sh collect a9 demo_randomized --episodes "${episodes}" --max-attempts "${attempts}" \
    --seed-start "${seed}" --out-root "data/a9_${tag}" && code=0 || code=$?
  echo "collect exit ${code} at $(date -Is)"
  echo DONE
} >> "${out}/collect.log" 2>&1
