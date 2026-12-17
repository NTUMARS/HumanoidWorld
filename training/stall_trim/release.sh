#!/usr/bin/env bash
# Stall-trimmed release of one LeRobot v2.1 dataset, end to end (plan -> export -> decoded check -> close -> repeat
# -> final check of every episode -> format comparison with the source). Nothing is uploaded.
#   bash release.sh <source root> <work dir> <label> [profile] [workers]
# Result: <work dir>/release (the dataset; the final check recorded in meta/stall_trim_3factor.json decoded_check),
# <work dir>/plan_final.json, <work dir>/logs/{verify_final,compare}.*.
# The release is valid only if verify_final.json has n_problems == 0 and n_holds == 0 and compare.log shows no
# unexpected difference. PYTHON overrides the interpreter (needs numpy, pyarrow, av, opencv-python-headless).
set -euo pipefail
SRC=$1 WORK=$2 LABEL=$3 PROFILE=${4:-} W=${5:-12}
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PYTHON:-python}
mkdir -p "$WORK/logs" "$WORK/plans"
export PYTHONIOENCODING=utf-8
plan="$WORK/plans/r1.json"
[ -f "$plan" ] || $PY "$HERE/plan.py" "$SRC" "$plan" ${PROFILE:+--profile $PROFILE} --workers "$W" | tee "$WORK/logs/plan.log"
prev="" changed=""
for r in 1 2 3 4 5 6; do
  out="$WORK/r$r"
  rm -rf "$out" "$out.partial"
  $PY "$HERE/export.py" "$SRC" "$plan" "$out" --label "$LABEL" --workers "$W" ${prev:+--reuse "$prev"} > "$WORK/logs/export_r$r.log" 2>&1
  ver="$WORK/logs/verify_r$r.json"
  $PY "$HERE/verify.py" "$out" "$plan" "$ver" --workers "$W" ${changed:+--episodes "$changed"} > "$WORK/logs/verify_r$r.log" 2>&1
  echo "round $r: $(tail -1 "$WORK/logs/verify_r$r.log")"
  if $PY -c "import json,sys; sys.exit(0 if json.load(open(r'$ver'))['n_holds']==0 else 1)"; then break; fi
  next="$WORK/plans/r$((r+1)).json"
  $PY "$HERE/fix_decoded.py" "$SRC" "$plan" "$ver" "$next" | tee "$WORK/logs/fix_r$r.log"
  plan=$next; changed=$(cat "$next.changed"); prev=$out
done
rm -rf "$WORK/release"; mv "$out" "$WORK/release"; cp "$plan" "$WORK/plan_final.json"
$PY "$HERE/verify.py" "$WORK/release" "$WORK/plan_final.json" "$WORK/logs/verify_final.json" --workers "$W" --record "$SRC" > "$WORK/logs/verify_final.log" 2>&1
echo "final: $(grep '"checked"' "$WORK/logs/verify_final.log" | tail -1)"
$PY "$HERE/compare_format.py" "$SRC" "$WORK/release" --videos-all > "$WORK/logs/compare.log" 2>&1
cat "$WORK/logs/compare.log"
