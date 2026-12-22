# b1 closed-loop policy evaluation: tools

> **Public G1 evaluation.** Follow the [G1 guide](../../../../../G1_PAIR.md) and use
> `bash scripts/g1.sh` with an explicit policy. It uses shared host loopback by default.
> The commands below describe standalone tools. Their optional isolation and stopping rules
> apply to the individual examples.

The b1 (rice ball into the microwave, door closed) policy evaluation on the standard SONIC and the task's own
environment (`configs/tasks/b1.yaml`, `src/humanoid_newton/tasks/b1.py`).

## Expert replay at 30 Hz without a model

Install with `bash install.sh --scene eai_room_fridge_001 --task b1`, then `bash scripts/hb.sh check b1`. Keep
`--task b1` to scope the installer to this task. The replay needs local copies of the untrimmed v2 exports of the
original collection, the 30 Hz export and its 50 Hz companion (`$D30`, `$D50`). They are not part of the public
dataset, whose `data/b1-riceball-microwave` (`evaluation/train.py --task b1 --fetch-only`) is the pause-trimmed
training release.

```bash
PY=.venv_sim/bin/python
TOOLS=evaluation/runners/task_data/b1/tools/policy_eval
D30=$PWD/data/b1/expert30
D50=$PWD/data/b1/expert50
"$PY" "$TOOLS/check_expert.py" --dataset30 "$D30" --dataset50 "$D50" \
    --output data/b1/inputs.json
"$PY" "$TOOLS/replay_dataset.py" --dataset30 "$D30" --dataset50 "$D50" \
    --episodes 0-9 --lanes 1 --output data/eval/b1/expert30 -- --token-rate 30 --replay-hands measured30
```

The CPU check verifies the layout, action streams and recorded final geometry of all 200 episodes. It cannot establish task success.
The second command replays ten expert seeds through the queue's `b1_gen_eval.py` runner. Each 30 Hz action
consists of the 64 training token components and 12 measured INSPIRE openings. The controller runs at 50 Hz.
The companion export supplies the tick-to-frame map and a consistency check. Use a fresh output folder for
`--token-rate 50 --replay-hands command50` (original control targets) or `--token-rate 50 --replay-hands measured30`
(old hybrid check). Stop at the recording end or an earlier task stop.

Inspect `summary.json` and `epNNN/policy_result.json` for seeds, hand source, token rate, stage events,
reward and deviation. Check `replay_actions.npz` for the 76 values submitted at each control tick and the
corresponding 30 Hz row. This checks commands sent by the runner and cannot prove delivery inside SONIC.
Standard SONIC starts with different history from collection, so open-loop playback
can drift. Exclude these diagnostics from policy scores.

## Standard evaluation

Use [the fixed B1 suite](../../../../../task_suites/README.md#reproduce-b1) to download and check the
published baselines, run the shared queue and reproduce the 350 cases. The manual queue below retains the original
per-frame sampling seeds for comparison with historical results. Do not combine those runs with fixed-suite results.

## Legacy manual queue

From the repository root, after step 0 below (install, checkpoint registered in `deploy.yml`). `P` is the checkpoint,
`OUT` the evaluation folder (git-ignored).

```bash
P=ACT/b1v2_b512_s4000
OUT=data/eval/b1/$P/full350
# Five Kosmo captures, installed with the asset library (scripts/g1.sh --download). Export HB_KOSMO_DIR as
# their folder (the runner.input of evaluation/tasks/g1/b1.yaml) before this step.
.venv_sim/bin/python evaluation/runners/task_data/b1/tools/generalization/place_scenes.py "$HB_KOSMO_DIR" \
  --receipt data/eval/b1/kosmo.json
# A and C inputs (once, before a parallel queue): floor textures and the scaled rice balls
.venv_sim/bin/python evaluation/runners/task_data/b6/tools/generalization/gen_textures.py cache/b6_generalization/textures
.venv_sim/bin/python evaluation/runners/task_data/b1/tools/generalization/make_scaled_rice.py
# the 350 rollouts, one queue (detached; progress in $OUT/queue_state.txt, rollout logs in $OUT/logs/)
mkdir -p $OUT
for s in $(seq 200000 200049) $(seq 210000 210299); do echo "$P $s s$s"; done > $OUT/runs.txt
PYTHONPATH=src:evaluation setsid nohup .venv_sim/bin/python evaluation/eval_queue.py --out $OUT --workers 2 \
  --runner 'evaluation/runners/b1_gen_eval.py --policy {policy} --seed {seed} --task-text {task} --output {output}' \
  --task 'Pick up the rice ball with the left hand, put it into the microwave, and close the microwave door.' \
  >> $OUT/queue.log 2>&1 < /dev/null &
# when the queue log says QUEUE_DONE: the summary (plain and generalization apart, the A-E table)
.venv_sim/bin/python evaluation/runners/task_data/b1/tools/policy_eval/summarize.py --dir $OUT
```

- Keep `HB_KOSMO_DIR` exported for the queue. Its root must contain `environments/`.
- Workers: a rollout takes about 8-9 GB of GPU memory with its renderer; the queue starts one only when
  `--min-free-gpu-mb` (default 9000) is free. On a shared card, stay at 1-2 workers. About 10 min a rollout.
- Disk: about 35 MB a rollout (12 GB for 350), plus OVRTX's datastore cache of the E scenes (about 1-3 GB a scene,
  in the venv's `ovrtx/bin/cache/DerivedDataCache`). On a small disk, gzip the finished rollouts' `episode/*.jsonl`
  (the summary does not read them).
- For the standalone queue, set `HB_ROLLOUT_WRAPPER=env` to select shared host loopback.
  Without an explicit setting, the queue uses `bwrap` if installed or `evaluation/netns.sh` otherwise.
- Invalid rollouts (an error, grey frames) are reported by the summary; move `$OUT/s<seed>` / `$OUT/s<seed>.failed`
  aside and restart the queue: it runs only the seeds without a result, with the same seed.
- A single rollout, to check the setup first:
  `PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation .venv_sim/bin/python evaluation/runners/b1_gen_eval.py --policy $P --seed 210030 --output $OUT/check_s210030`
  (C taller rice ball; about 10 min, `policy_result.json` and `policy_cameras.mp4` in that folder).

## Reference

0. Setup (as b6): `bash install.sh --scene eai_room_fridge_001 --task b1` (the scene, the microwave and the b1 rice ball
   `rice_roll_scan_big_1101_002`, pinned in `assets/distribution.json`), then `bash scripts/hb.sh check b1`. The
   checkpoints (registered in `evaluation/policy/<Policy>/deploy.yml`; point `path`/`python` at your copies):
   - ACT `ACT/b1v2_b512_s4000`: `hf://humanoid-benchmark/act` `b1-riceball-microwave/b512-v2/step-004000`
     (`config.json`, `model.pt`, `protocol.json`), served by the `evaluation/baselines/requirements.txt` environment;
   - GR00T N1.7 `GR00T_N17/b1v2_b512_s4000`: `hf://humanoid-benchmark/groot`
     `b1-riceball-microwave/b512-v2/step-004000` (`config.json`, `model.safetensors.index.json`, the two
     `model-0000*-of-00002.safetensors`, `processor_config.json`, `statistics.json`, `embodiment_id.json`,
     `protocol.json`, `trainer_state.json`), the `variant: hb` environment of the other hb entries (a GR00T runtime and
     `nvidia/Cosmos-Reason2-2B` @9ce19a19 in its `hf_hub_cache`); verified with upstream Isaac-GR00T 7aa0bca, torch
     2.9.0+cu128, transformers 4.57.3, flash-attn 2.8.3. Its server runs offline (`HF_HUB_OFFLINE=1`): the Cosmos
     snapshot must be in the cache before the first run.
1. Rollouts: `evaluation/runners/b1_policy_eval.py --policy <P>/<ckpt> --seed <s>` (the v2 dataset's L1 + L3 start, 60
   policy seconds, success judged at every frame and ending the episode). Plain seeds 200000-200049 (the v2 training
   seeds are 170008-180003: no evaluation seed is a training layout). Many rollouts: `evaluation/eval_queue.py`
   ([fast evaluation](../../../../../README.md#baselines-and-parallel-evaluation)) with
   `--runner 'evaluation/runners/b1_policy_eval.py --policy {policy} --seed {seed} --task-text {task} --output {output}'`,
   `--task 'Pick up the rice ball with the left hand, put it into the microwave, and close the microwave door.'` and a
   `runs.txt` of `<Policy>/<checkpoint> <seed> <Policy>/s<seed>` lines. A b1 rollout needs about 5 GB GPU besides
   the policy server (GR00T N1.7 about 8 GB, ACT about 1 GB).
   Generalization (A 100 + B-E 50, seeds 210000-210299, [suite](../../generalization.md)): the same queue with
   `--runner 'evaluation/runners/b1_gen_eval.py --policy {policy} --seed {seed} --task-text {task} --output {output}'`.
   That runner also takes the plain seeds (b1_policy_eval.py unchanged), so a complete evaluation is one folder and one
   queue: a `runs.txt` of the 350 seeds 200000-200049 + 210000-210299. A rollout folder is about 35 MB, 28 of them
   the episode logs (`episode/*.jsonl`, not read by the summary; gzip them on a small disk: about 8 MB a rollout).
   E uses the five Kosmo captures of the asset library as above. The floor
   textures and the scaled rice balls (C) are built on first use (`evaluation/runners/task_data/b6/tools/generalization/gen_textures.py`,
   `evaluation/runners/task_data/b1/tools/generalization/make_scaled_rice.py`); build them once before a parallel queue.
2. Summary: `summarize.py --dir <evaluation folder>`: success with Wilson 95 % intervals, the stage reach (touch,
   grasp, carry, place, door closed: the stage events the runner recorded), success times, stop reasons, a per-seed
   table across policies (`summary.json`, `summary.md`). Invalid rollouts (an error, grey policy views) are listed and
   re-run with the same seed. Generalization rollouts add a table per category and sub-kind.
3. Checks:
   - `offline_policy_check.py <checkpoint> <dataset30> <episode> <out>`: a baselines checkpoint (ACT, DP, FM-DiT, ...)
     on a recorded v2 episode's own frames and state, its predicted chunks against the recorded rows, with "keep the
     current row" as the reference. Run it before closed-loop runs: a checkpoint that does not beat the reference on
     its training data will not act in closed loop either.
   - `replay_dataset.py --dataset30 <...> --dataset50 <...> --output <dir> --episodes 0-9`: the v2 episodes replayed
     open loop through `b1_policy_eval.py --replay-episode` (the environment check: does the recorded action reproduce
     the recorded success here?).

The stage events, each at its first frame:

| Event | Rule |
| --- | --- |
| `rice_touched` | a hand's thumb, fingers or palm on the rice ball |
| `rice_lifted` (grasp) | the rice ball's centre at least 3 cm above its start on every frame of 0.5 s, a hand on it at the window's start |
| `rice_at_microwave` (carry) | after the grasp, the centre within 10 cm of the cooking cavity box |
| `rice_placed` (place) | the centre inside the cavity box, no hand on it |
| `door_closed` | the door within 2 deg of closed |
| `success` | the task's `run_reward` (placed, released, door closed, desk unmoved, standing); the episode ends here |
| `rice_on_floor`, `robot_fell` | the episode ends 2 s after the first, at the second |

Physics and SONIC are not bit-reproducible (evaluation/README.md, fairness and limits): a seed re-run can end
differently. Compare checkpoints over the whole seed set, paired by seed.
