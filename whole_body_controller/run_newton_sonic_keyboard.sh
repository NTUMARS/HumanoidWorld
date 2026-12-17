#!/usr/bin/env bash
# Compatibility entry point for the original terminal workflow.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${repo_root}/whole_body_controller/sonic/run.sh" "$@"
