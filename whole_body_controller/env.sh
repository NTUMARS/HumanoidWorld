#!/usr/bin/env bash
# Source this file; all paths are resolved relative to the delivered folder.
delivery_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export TCL_LIBRARY="${delivery_root}/runtime/tcltk/tcl8.6"
export TK_LIBRARY="${delivery_root}/runtime/tcltk/tk8.6"
export PYTHONPATH="${delivery_root}:${delivery_root}/external_dependencies/unitree_sdk2_python"
export CYCLONEDDS_HOME="${delivery_root}/runtime/cyclonedds"
export LD_LIBRARY_PATH="${delivery_root}/runtime/lib:${delivery_root}/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="${delivery_root}/.venv_newton312/bin:${PATH}"
