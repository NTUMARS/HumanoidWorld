#!/usr/bin/env bash
set -euo pipefail
controller_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-drive}" in
    -h|--help|help)
        echo "Usage: bash whole_body_controller/run.sh [drive|terminal]"
        echo "drive: Newton + SONIC desktop hold-to-drive controller (default)"
        echo "terminal: Newton + original SONIC terminal keyboard controller"
        echo "Simulation only. Read whole_body_controller/README.md before use."
        exit 0
        ;;
    drive|terminal)
        exec bash "${controller_root}/sonic/run.sh" "${1:-drive}"
        ;;
    *) echo "Unknown mode: $1. Use --help." >&2; exit 2 ;;
esac
