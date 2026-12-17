#!/usr/bin/env bash
# One-command Newton + original SONIC + hold-to-drive desktop keyboard adapter.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${repo_root}/whole_body_controller/run.sh" drive
