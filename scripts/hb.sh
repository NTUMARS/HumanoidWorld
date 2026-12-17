#!/usr/bin/env bash
# Benchmark v2 entry point (RoboDojo scripts/robodojo.sh style): bash scripts/hb.sh [--gpu N] <command> [options]
# Thin wrapper around humanoid_newton.cli.hb: repository root, simulation interpreter, PYTHONPATH, and for smoke and
# collect a private network namespace per run (SONIC uses DDS domain 0 and ZMQ 5556; docs/handoff.md, Running).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: bash scripts/hb.sh [--gpu N] <command> [options]

CPU commands:
  doctor        Interpreters, SONIC binary and models, scene payloads, GPU, real-robot jobs, network namespaces
  tasks         List the v2 tasks (id, scene, instruction)
  check TASK    Validate one task: config, scene, scene assets, layout, randomization, task class
  export ...    LeRobot v2.1 export of accepted episodes (humanoid_newton.collect.cli)
  summarize ... Collection summary (humanoid_newton.collect.cli)
GPU commands (smoke and collect run in their own network namespace):
  smoke TASK [--seed N] [--levels L1+L3] [--output DIR] [--record]
                One episode: setup, reset, expert, reward; writes smoke_result.json to
                evaluation/runners/task_data/TASK/<time>_smoke<seed>/ and a row to evaluation/runners/task_data/TASK/rollouts.md
  collect ...   Seed search until N accepted episodes (humanoid_newton.collect.cli)
  render ...    Offline renders of accepted episodes (humanoid_newton.collect.cli)

Options:
  --gpu N       CUDA_VISIBLE_DEVICES for this run (default: inherited)
  -h, --help    This help; `bash scripts/hb.sh <command> --help` for command options

Environment:
  HB_PYTHON     Simulation interpreter (default: .venv_sim/bin/python of this checkout, else of the main
                checkout when this checkout is a git worktree)

GPU commands do not start while a real-robot job runs (g1_deploy_onnx_ref on enp4s0, serve_aura_robot.py):
exit 75, retry later.
EOF
}

resolve_python() {
  if [[ -n "${HB_PYTHON:-}" ]]; then
    printf '%s\n' "${HB_PYTHON}"
    return
  fi
  if [[ -x "${ROOT_DIR}/.venv_sim/bin/python" ]]; then
    printf '%s\n' "${ROOT_DIR}/.venv_sim/bin/python"
    return
  fi
  # A linked worktree shares the environments of the main checkout (they are not disposable caches).
  local common main
  common="$(git -C "${ROOT_DIR}" rev-parse --git-common-dir 2>/dev/null || true)"
  if [[ -n "${common}" ]]; then
    [[ "${common}" = /* ]] || common="${ROOT_DIR}/${common}"
    main="$(cd "$(dirname "${common}")" && pwd)"
    if [[ "${main}" != "${ROOT_DIR}" && -x "${main}/.venv_sim/bin/python" ]]; then
      echo "[hb] using the main checkout's interpreter: ${main}/.venv_sim/bin/python" >&2
      printf '%s\n' "${main}/.venv_sim/bin/python"
      return
    fi
  fi
  echo "[hb] no simulation interpreter: run bash install.sh, or set HB_PYTHON" >&2
  exit 2
}

# Private loopback-only network namespace, as docs/handoff.md runs SONIC: unshare, or bwrap where Ubuntu's AppArmor
# blocks unprivileged user namespaces for unshare. Where neither works (user namespaces disabled, e.g. SLURM nodes),
# or with HB_NETWORK=host, the run shares the host loopback with its own DDS domain and ZMQ ports: the smallest domain
# no running controller of this user holds (env/robot.py controller_endpoint; the delivered executable's domain 0 is
# mapped by the infra/newton/sonic_dds_domain_shim.c preload, built on first use).
free_sonic_domain() {
  # Reserved with a lock file held for this process's lifetime (the descriptor is inherited by the exec'd run), so
  # runs starting together cannot pick one domain while their controllers are still being launched.
  local used="" entry exe domain
  for entry in /proc/[0-9]*; do
    exe="$(readlink "${entry}/exe" 2>/dev/null)" || continue
    [[ "$(basename "${exe}")" == g1_deploy_onnx_ref ]] || continue
    domain="$(tr '\0' '\n' < "${entry}/environ" 2>/dev/null | sed -n 's/^SONIC_DDS_DOMAIN=//p')"
    used="${used} ${domain:-0}"
  done
  mkdir -p "${ROOT_DIR}/cache/sonic_domains"
  for domain in $(seq 0 63); do
    [[ " ${used} " == *" ${domain} "* ]] && continue
    exec {HB_DOMAIN_LOCK}>"${ROOT_DIR}/cache/sonic_domains/${domain}.lock"
    if flock -n "${HB_DOMAIN_LOCK}"; then
      HB_SONIC_DOMAIN="${domain}"
      return
    fi
    exec {HB_DOMAIN_LOCK}>&-
  done
  echo "[hb] no free SONIC DDS domain in 0..63" >&2
  exit 1
}
run_isolated() {
  if [[ "${HB_NETWORK:-}" != "host" ]]; then
    if unshare --user --map-root-user --net true 2>/dev/null; then
      exec unshare --user --map-root-user --net bash -c 'ip link set lo up && exec "$@"' hb-netns "$@"
    fi
    if command -v bwrap >/dev/null 2>&1 && bwrap --dev-bind / / --unshare-net -- true 2>/dev/null; then
      exec bwrap --dev-bind / / --unshare-net -- "$@"
    fi
  fi
  # Run in this shell: command substitution would close the reservation FD
  # before the controller starts, allowing concurrent runs to choose the same domain.
  free_sonic_domain
  local domain="${HB_SONIC_DOMAIN}"
  export SONIC_DDS_DOMAIN="${domain}" SONIC_ZMQ_PORT=$((5556 + 2*domain)) SONIC_ZMQ_OUT_PORT=$((5557 + 2*domain))
  echo "[hb] no private network namespace: host loopback, DDS domain ${domain}, ZMQ ${SONIC_ZMQ_PORT}/${SONIC_ZMQ_OUT_PORT}" >&2
  exec "$@"
}

gpu=""
command=""
declare -a args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      if [[ $# -lt 2 || "$2" == -* ]]; then
        echo "[hb] Missing value for --gpu" >&2
        exit 2
      fi
      gpu="$2"
      shift 2
      ;;
    --gpu=*)
      gpu="${1#--gpu=}"
      shift
      ;;
    -h|--help)
      if [[ -z "${command}" ]]; then
        usage
        exit 0
      fi
      args+=("$1")
      shift
      ;;
    *)
      if [[ -z "${command}" ]]; then
        command="$1"
      else
        args+=("$1")
      fi
      shift
      ;;
  esac
done

if [[ -z "${command}" ]]; then
  usage >&2
  exit 2
fi
if [[ -n "${gpu}" ]]; then
  if [[ ! "${gpu}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "[hb] --gpu needs a device index such as 0 or 0,1, got '${gpu}'" >&2
    exit 2
  fi
  export CUDA_VISIBLE_DEVICES="${gpu}"
fi

python="$(resolve_python)"
wbc="${ROOT_DIR}/whole_body_controller"
export HB_SIM_PYTHON="${python}"
export PXR_WORK_THREAD_LIMIT=1
export CYCLONEDDS_HOME="${wbc}/runtime/cyclonedds"
# src, plus the controller packages and the Unitree SDK bindings the SONIC bridge imports (docs/handoff.md).
export PYTHONPATH="${ROOT_DIR}/src:${wbc}:${wbc}/external_dependencies/unitree_sdk2_python"

case "${command}" in
  smoke|collect)
    run_isolated "${python}" -m humanoid_newton.cli.hb "${command}" ${args[@]+"${args[@]}"}
    ;;
  *)
    exec "${python}" -m humanoid_newton.cli.hb "${command}" ${args[@]+"${args[@]}"}
    ;;
esac
