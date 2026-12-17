#!/usr/bin/env bash
set -euo pipefail
delivery_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == replay ]]; then
    shift
    exec bash "$delivery_root/../infra/newton/run_project.sh" --replay "$@"
fi
# Catalog scenarios use the framework environment; leave standalone defaults intact.
for argument in "$@"; do
    if [[ "$argument" == --task || "$argument" == --task=* ]]; then
        if [[ "${1:-}" == sim ]]; then shift; fi
        exec bash "$delivery_root/../infra/newton/run_project.sh" "$@"
    fi
done
source "${delivery_root}/env.sh"
cd "${delivery_root}"
case "${1:-sim}" in
    sim)
        if [[ $# -gt 0 ]]; then shift; fi
        exec python -m whole_body_controller.sonic.recording_cli "$@"
        ;;
    --record|--tasks) exec python -m whole_body_controller.sonic.recording_cli "$@" ;;
    record)
        if [[ $# -eq 1 || "${2:-}" == --* ]]; then
            shift
            exec python -m whole_body_controller.sonic.recording_cli --record "$@"
        fi
        export NEWTON_CAMERA=1
        export NEWTON_RECORD_DIR="${2:-${delivery_root}/outputs/newton}"
        exec bash run_newton_sonic_drive.sh
        ;;
    camera)
        exec .venv_newton312/bin/python -m gear_sonic.scripts.run_camera_viewer \
            --camera-host 127.0.0.1 --camera-port "${NEWTON_CAMERA_PORT:-5555}" \
            --fps "${NEWTON_CAMERA_FPS:-10}"
        ;;
    check) exec .venv_newton312/bin/python delivery_check.py ;;
    smoke) exec .venv_newton312/bin/python newton_smoke_check.py ;;
    -h|--help)
        echo "Usage: bash run.sh [sim|record [OUTPUT_DIR]|camera|check|smoke]"
        echo "       bash run.sh --record [--tasks TASK_NAME]"
        echo "       bash run.sh sim --task household_collection --record [--tasks DATASET_NAME]"
        echo "       bash run.sh sim --task household_collection --input pico --record [--tasks DATASET_NAME]"
        echo "Recordings: ../datasets/TASK_NAME/episode_*/; unnamed tasks use demo1, demo2, ..."
        echo "sim: one control window with both camera views; 9 starts, WASD drives, Space stops, R records"
        echo "record: same window with custom output directory; check: read-only environment check"
        ;;
    *) echo "Unknown command: $1" >&2; exit 2 ;;
esac
