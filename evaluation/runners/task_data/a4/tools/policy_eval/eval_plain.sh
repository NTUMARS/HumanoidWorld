#!/bin/bash
# The plain evaluation of a registered checkpoint on task a4: fixed seeds from the production's own randomization
# (L1 + L3: the rack +-5 cm and +-30 deg with its garment, the robot's start +-15 cm and +-20 deg), seeds 230000 up
# (no collected episode has them: the collections used 1000-1191 and 2000-2383), 60 policy seconds each
# (evaluation/runners/a4_policy_eval.py), through the shared queue (evaluation/eval_queue.py: one policy server, WORKERS
# rollouts at a time, each in its own bwrap loopback). One detached job.
#
#   bash evaluation/runners/task_data/a4/tools/policy_eval/eval_plain.sh <Policy>/<checkpoint> [N=50] [WORKERS=2]
#
# N: 50, the standard pipeline's plain part; 10 for a first look; up to 100 with more of the same seeds. Every seed runs, whatever the results so far.
# PIN (environment, default config): the garment runtime's grip pin. config = as configs/tasks/a4.yaml has it, the
# environment the data were collected in (the pin on); PIN=off runs without it (the rule for policy
# evaluations; the folder is then plain<N>_pin_off), see the runner's docstring.
# The checkpoint must be registered in evaluation/policy/<Policy>/deploy.yml. Progress in
# data/eval/a4/<Policy>/<checkpoint>/plain<N>/queue_state.txt, rollout logs in its logs/, the summary (summary.md)
# at the end; the job's own log is chain.log, its last line EVAL_DONE. Run it again to continue (finished seeds are
# kept). An invalid rollout (an error, grey policy views; the summary lists them) is re-run with its own seed: move
# its folder s<seed> (or the mark s<seed>.failed) aside and run this again. Stop it by its process group.
# The queue holds a rollout back until 9 GB of GPU memory and 32 GB of RAM are free; its wait for an empty GPU before
# the first policy is off by default here (WAIT_EMPTY_MB=0: its own default, 28 GB, is more than a 24 GB card has).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"; cd "$ROOT"
P=$1; N=${2:-50}; WORKERS=${3:-2}; SEED0=${SEED0:-230000}; PIN=${PIN:-config}
case "$PIN" in config|on|off) ;; *) echo "PIN must be config, on or off" >&2; exit 2;; esac
OUT=data/eval/a4/$P/plain$N; [ "$PIN" = config ] || OUT=${OUT}_pin_$PIN
PY="${HB_PYTHON:-.venv_sim/bin/python}"
if [ "${A4_EVAL_FOREGROUND:-0}" != 1 ]; then
  mkdir -p "$OUT"
  A4_EVAL_FOREGROUND=1 setsid nohup bash "${BASH_SOURCE[0]}" "$P" "$N" "$WORKERS" >> "$OUT/chain.log" 2>&1 < /dev/null &
  sleep 2
  echo "evaluation started: $OUT (pgid $(ps -o pgid= -p $! | tr -d ' '))"
  exit 0
fi
say() { echo "$(date +%F_%T) $*"; }
# SONIC's start-up deadline (default 120 s; the scene build alone takes about 100 s on a busy machine, and a rollout
# that misses it is invalid): 600 s as on the 4090 nodes (env/task_env.py)
export HB_SONIC_STARTUP_TIMEOUT_S="${HB_SONIC_STARTUP_TIMEOUT_S:-600}"
TASK="$(PYTHONPATH=src $PY -c "from humanoid_newton.env.registry import load_task_config; print(load_task_config('a4')['instruction'])")"
[ -f "$OUT/runs.txt" ] || for s in $(seq "$SEED0" $((SEED0 + N - 1))); do echo "$P $s s$s"; done > "$OUT/runs.txt"
queue() {
  PYTHONPATH=src:evaluation $PY evaluation/eval_queue.py --out "$OUT" --runs "$1" --workers "$WORKERS" \
    --wait-empty-mb "${WAIT_EMPTY_MB:-0}" \
    --runner "evaluation/runners/a4_policy_eval.py --policy {policy} --seed {seed} --task-text {task} --grip-pin $PIN --output {output}" \
    --task "$TASK" >> "$OUT/queue.log" 2>&1 < /dev/null || say "the queue exited $? (see $OUT/queue_state.txt)"
}
tally() {  # "<valid> <successes>" of the runs file's rollouts
  $PY - "$OUT" "$1" <<'PYEOF'
import json, sys
from pathlib import Path
out, valid, won = Path(sys.argv[1]), 0, 0
for line in Path(sys.argv[2]).read_text().split('\n'):
    if not line.strip() or line.startswith('#'):
        continue
    f = out/line.split()[2]/'policy_result.json'
    if f.exists():
        r = json.loads(f.read_text())
        if r.get('error') is None and not r.get('invalid') and 'success' in r:
            valid, won = valid + 1, won + bool(r['success'])
print(valid, won)
PYEOF
}
say "$P start ($OUT): $N seeds from $SEED0, $WORKERS at a time, grip pin $PIN"
queue "$OUT/runs.txt"
read -r V S <<< "$(tally "$OUT/runs.txt")"
$PY evaluation/runners/task_data/a4/tools/policy_eval/summarize.py --dir "$OUT" > /dev/null 2>&1 || say "summary failed"
say "$P end: $S successes of $V valid ($N listed)"
say "EVAL_DONE"
