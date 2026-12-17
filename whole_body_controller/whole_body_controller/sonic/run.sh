#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
newton_python="${repo_root}/.venv_newton312/bin/python"
newton_log="${repo_root}/newton_sonic.log"
control_mode="${1:-terminal}"
if [[ "${control_mode}" == drive ]]; then
    export NEWTON_UI_DIR="$(mktemp -d /tmp/newton-operator-XXXXXX)"
fi
if [[ "${control_mode}" != terminal && "${control_mode}" != drive ]]; then
    echo "Usage: bash run_newton_sonic_keyboard.sh [terminal|drive]" >&2
    exit 1
fi
if [[ "${control_mode}" == drive && ! -x "${repo_root}/gear_sonic_deploy/target/release/g1_deploy_onnx_ref" ]]; then
    echo "Build SONIC first with gear_sonic_deploy/deploy.sh." >&2
    exit 1
fi

if [[ ! -x "${newton_python}" ]]; then
    echo "Missing .venv_newton312. Run: bash install_scripts/install_newton_sim.sh" >&2
    exit 1
fi

required_files=(
    "${repo_root}/gear_sonic_deploy/policy/sonic_v1_1/model_encoder.onnx"
    "${repo_root}/gear_sonic_deploy/policy/sonic_v1_1/model_decoder.onnx"
    "${repo_root}/gear_sonic_deploy/policy/sonic_v1_1/observation_config.yaml"
    "${repo_root}/gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx"
)
for required_file in "${required_files[@]}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Missing required model: ${required_file}" >&2
        exit 1
    fi
done

cleanup() {
    if [[ -n "${sim_pid:-}" ]] && kill -0 "${sim_pid}" 2>/dev/null; then
        kill -TERM "${sim_pid}" 2>/dev/null || true
        wait "${sim_pid}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "Starting Newton G1 + INSPIRE on flat ground..."
viewer_option=--enable-onscreen
if [[ "${control_mode}" == drive ]]; then
    viewer_option=--no-enable-onscreen
    export NEWTON_CAMERA=1
fi
"${newton_python}" -u -m gear_sonic.scripts.run_sim_loop \
    --simulator newton \
    --wbc-version sonic_model12_inspire \
    --virtual-scene none \
    "${viewer_option}" >"${newton_log}" 2>&1 &
sim_pid=$!

for _ in $(seq 1 80); do
    if ! kill -0 "${sim_pid}" 2>/dev/null; then
        echo "Newton exited during startup. Last log lines:" >&2
        tail -n 40 "${newton_log}" >&2
        exit 1
    fi
    if grep -q "\[newton\] ready" "${newton_log}"; then
        break
    fi
    sleep 0.25
done

if ! grep -q "\[newton\] ready" "${newton_log}"; then
    echo "Newton startup timed out. Last log lines:" >&2
    tail -n 40 "${newton_log}" >&2
    exit 1
fi

echo "Newton is ready; the original virtual elastic band supports the robot."
if [[ "${control_mode}" == drive ]]; then
    echo "Wait for ready, then press 9 once to release. SONIC control and planner start automatically."
    echo "Hold W/S, A/D to steer; release to slow; Space or focus loss to stop. R toggles recording."
    "${newton_python}" -m whole_body_controller.sonic.drive_keyboard
    exit 0
fi
echo "Starting SONIC v1.1 keyboard controller..."
echo "Controls: terminal ] start; Newton window 9 release band; terminal ENTER planner, 1 slow-walk, W/S/A/D move, R stop, O exit"

if [[ -z "${TensorRT_ROOT:-}" && -f "${repo_root}/runtime/lib/libnvinfer.so.10" ]]; then
    export TensorRT_ROOT="${repo_root}/runtime"
fi

cd "${repo_root}/gear_sonic_deploy"
bash deploy.sh \
    --cp policy/sonic_v1_1/model \
    --obs-config policy/sonic_v1_1/observation_config.yaml \
    --planner planner/target_vel/V2/planner_sonic.onnx \
    --input-type keyboard \
    sim
