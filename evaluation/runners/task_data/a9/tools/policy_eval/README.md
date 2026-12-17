# a9 closed-loop policy evaluation: tools

> **Public G1 evaluation.** Follow the [G1 guide](../../../../../G1_PAIR.md) and use
> `bash scripts/g1.sh` with an explicit policy. It uses shared host loopback by default.
> The commands below describe standalone tools. Their optional isolation and stopping rules
> apply to the individual examples.

The evaluation of a learned policy on task a9 (walk to the pedal bin and open its lid with the left foot; scene
`eai_room_fridge_001`) in the environment the training data were collected in: the task's own reset, randomization,
controller and reward (`configs/tasks/a9.yaml`, `src/humanoid_newton/tasks/a9.py`), behind the project's policy
interface ([evaluation/README.md](../../../../../README.md)): a registered policy served by
`evaluation/serve_policy.py`, rollouts queued by `evaluation/eval_queue.py`.

| | |
| --- | --- |
| Unified interface | `evaluation/task_suites/run_suite.py --task A9` (as A3 / A7 / A1; [Reproduce A9](../../../../../task_suites/README.md#reproduce-a9)): the fixed 50 ordinary + 300 generalization cases of `evaluation/task_suites/a9/cases_20261212.json`, `seeds.json`, `evaluation_protocol.json` |
| Runner | `evaluation/runners/a9_policy_eval.py` (its docstring is the reference): closed loop, and the replay of a dataset episode; `evaluation/runners/a9_gen_eval.py` in front of it for the suite (`--case-id`) and the generalization cases |
| Start | `reset(seed, L1 + L3)`: the robot's start x and y +-30 cm and heading +-20 deg, the bin anywhere in its +-15 cm square that overlaps nothing; ready posture, hands open with the thumbs opposed, stable standing for 5 s; then the policy's frame 0. The same seed gives the same start as a collected episode of that seed |
| Rate | 30 Hz policy frames (`frame_fps` 30, the dataset's); one query every 12 frames; each 20 ms SONIC tick takes its frame's row |
| Observation | head (`ego_view`) and chest views, 640 x 480, the project's splat profile and the mounts' colour LUT as the dataset videos; state44; the executed rows |
| Action | action76: SONIC motion token 64 + the commanded INSPIRE openings 6 + 6 (contract `g1_sonic_cmd`) |
| Success | the task's `run_reward`, judged at every frame, ending the episode: the lid at least 45 deg open for 1 s without a break, the pedal at least 10 deg down under the left foot, standing, the pelvis slower than 0.1 m/s. The bin may move a little: within 5 cm of its start (the runner's `BIN_TOL_M`; the collection's 5 mm screen, `success.prop_tol_m`, is not an evaluation criterion since 2026-12-12, assignee); its largest displacement is in every result (`task.bin_moved_max_mm`) |
| Budget | 60 policy seconds (the standard pipeline's; the expert takes 6-9 s) |
| Plain seeds | 240000 up (the collection used 2000-3409): 240000-240049 are the standard pipeline's plain 50 (the suite's `normal_001..050`), 240000-240099 the extended 100 |
| Sampling seed | the suite: the case's position in the full suite on every query (42-91 ordinary, 92-391 generalization; `--inference-seed`); the task's own tools: seed x 100000 + frame. A policy that does not sample (ACT decodes from the zero latent) gets the same request from both |
| Stage events | `at_bin`, `foot_on_pedal`, `pedal_pressed`, `lid_open`, `lid_held`, `success`; `bin_moved`, `robot_fell` |

The generalization suite (2026-12-12; seeds 250000-250299, `evaluation/runners/a9_generalization.py` `PIPELINE`, runner
`evaluation/runners/a9_gen_eval.py`) has all five categories wired, each trial changing one factor on the training's
randomization:

| Category | Trials | What changes |
| --- | --- | --- |
| A visual | 100 | b6's unified A: lighting gain, distractors, floor texture, colour cast, overexposure, noise and blur, camera pitch |
| B layout | 50 | the robot's start 0.45-0.75 m outside the training square (back, forward, left) or its heading 25-40 deg off; the bin 0.25-0.45 m along the wall or off the wall |
| C geometry | 50 | the bin x1.15 / x0.85, derived at run time by [scaled_bin.py](../generalization/scaled_bin.py) (no asset file); its back stays where the registered bin's stands |
| D robot state | 50 | b6's five arm postures added to the ready posture |
| E cross scene | 50 | five environments of `humanoid-benchmark/kosmo_assets` (`E_SCENES`), a visual swap at the placements of [kosmo_placements.json](../../../../../task_suites/a9/kosmo_placements.json) ([place_kosmo.py](../generalization/place_kosmo.py)) |

Each variant passed a one-second [preview](../generalization/preview.py) with a stable start and no grey frames.
The [case definitions](../../../../a9_generalization.py) give the parameter ranges and the
[case table](../../../../../task_suites/a9/cases_20261212.json) lists the settings for each seed.

E needs the five environments' captures (1.85 GB) in `data/kosmo_assets` (or `--kosmo-dir`), at the placement file's
revision; the runner compares each file's SHA-256 with the placement file and stops on a difference:

```bash
uv run --no-project --with huggingface-hub==1.31.0 --python python3 \
    evaluation/runners/task_data/a9/tools/generalization/fetch_kosmo.py
```

## Reproduce

From the repository root. `P` is the policy under test, `<Policy>/<checkpoint>` as registered in
`evaluation/policy/<Policy>/deploy.yml` ([evaluation/README.md](../../../../../README.md)); no model
belongs to this interface. One thing to set for a baseline with the min/max state normalizer (ACT, FM-DiT, ...): a9
never uses the hands, so the 12 measured hand dims of state44 are near-constant in the training data, and without
the project's state mask in the deploy entry's `config` (`state_mask_span: 0.02`, the official evaluation setting
since 2026-11-30) a policy stops at the start.

0. **Code.** This repository: the task (`configs/tasks/a9.yaml`, `src/humanoid_newton/tasks/a9.py`), the runners
   (`evaluation/runners/a9_policy_eval.py`, `a9_gen_eval.py`, `a9_generalization.py`, `a9_gen_cameras.py`), the suite
   (`evaluation/task_suites/a9/`) and these tools. Nothing else is needed.
1. **Simulation.** `install.sh` installs the environments, the runtime, the renderer and the scene's pinned files
   (`assets/distribution.json`: 329 files of `eai_room_fridge_001`, the three newest are A1's bread):
   ```bash
   bash install.sh --scene eai_room_fridge_001
   bash scripts/hb.sh check a9                   # CPU
   bash scripts/hb.sh doctor
   ```
   The asset repository `humanoid-benchmark/kosmo_assets`, revision dc5c9a37, holds the same scene files:
   [assets.lock.json](assets.lock.json) pins the 326 files a9's scene had on 2026-12-12 with size and SHA-256, equal
   to main's records (main's manifest still names the older `humanoid-benchmark-assets`; the bytes are the same). To
   take the scene from there, run main's installer with the lock before `install.sh`, which then verifies the files
   in place:
   ```bash
   uv run --no-project --with huggingface-hub==1.31.0 --python python3 infra/assets/install_scene_assets.py \
       --scene eai_room_fridge_001 --manifest evaluation/runners/task_data/a9/tools/policy_eval/assets.lock.json
   ```
   Every evaluation renders with main's renderer (OVRTX 0.5.1, installed by `install.sh`). The pedal bin's
   articulation and the room's cabinets are the repository's own git files: never copy `kosmo_assets`' `assets/` tree
   over a checkout, its copies of `eai_pedal_bin_001/physics/eai_pedal_bin.xml` (the 2026-10-20 version, before the
   foot blockers and the lid collider change) and of four lower-cabinet `.usda` files differ from `main`'s. The
   installer takes only the listed files.
2. **Policy.** Register the policy under test with its checkpoint path and Python
   (`evaluation/policy/<Policy>/deploy.yml`; the baselines: `evaluation/README.md#baselines-fm-dit-dp-act-ode`, the
   environment of `evaluation/baselines/requirements.lock.txt`). Contract: action76 with the commanded hands
   (`g1_sonic_cmd`), state44, the head and chest views, 30 Hz.
3. **E environments** (only for the E cases): the five captures, `fetch_kosmo.py` above.
4. **Dataset** (only for the replay check): the stall-trimmed release,
   `hf download humanoid-benchmark/a9-pedal-open --repo-type dataset --revision 37ccc5cd --local-dir <data>/a9-v2`
   (v1, the same episodes before the trim, is commit 8d432063 and also replays).
5. **The interface's check with the training data** (1-2 minutes an episode on a free machine, about 5 GB of GPU
   memory a lane and 1 GB for its policy server; `--no-views`: the action side only, 1.7 GB a lane):

   ```bash
   .venv_sim/bin/python evaluation/runners/task_data/a9/tools/policy_eval/replay_dataset.py --dataset <data>/a9-v2 \
       --output data/eval/a9/replay/check --episodes 0-9 --lanes 2 --policy $P
   ```

   Each episode is reset with its own seed and its recorded rows drive the robot open loop, as a policy's rows would.
   `summary.md`: how many reproduce the success, whether the reset drew the dataset's start, the deviation from the
   recorded states, the rendered views against the dataset's video frames, and the policy asked in shadow with the
   interface's observation and with the dataset's (both errors must be alike). Expected: the start equal in every
   episode.
6. **The evaluation** through the unified interface (about 5 GB of GPU memory a rollout besides the policy
   server's 1 GB; `$KOSMO`: the E captures, above):

   ```bash
   export PYTHONPATH="$PWD:$PWD/src:$PWD/evaluation:$PWD/whole_body_controller:$PWD/whole_body_controller/external_dependencies/unitree_sdk2_python"
   export HB_SONIC_STARTUP_TIMEOUT_S=600
   .venv_sim/bin/python -m evaluation.task_suites.run_suite --task A9 --suite ordinary --case-range 1:10 \
       --policy $P --out data/eval/a9/suite/ordinary10 -- --workers 2 --stagger-s 50      # the first 10 plain seeds
   .venv_sim/bin/python -m evaluation.task_suites.run_suite --task A9 --suite all \
       --policy $P --input "$KOSMO" --out data/eval/a9/suite/all -- --workers 2 --stagger-s 50   # plain 50 + 300
   ```

   The same plain seeds as one detached job with a summary (the task's own tool; the same
   rollouts for a seed):

   ```bash
   bash evaluation/runners/task_data/a9/tools/policy_eval/eval_plain.sh $P 10      # N rollouts, seeds 240000 up; 2 at a time
   cat data/eval/a9/$P/plain10/summary.md                          # when chain.log ends with EVAL_DONE
   ```

   One rollout by hand, to check the setup first:

   ```bash
   bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \
     PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \
     .venv_sim/bin/python evaluation/runners/a9_policy_eval.py --policy '$P' --seed 240000 --output data/eval/a9/check_s240000'
   ```

## What to compare

- `runs.txt` (the seeds), each rollout's `policy_result.json`: `success`, `stages`, `checks_at_end`, `task` (the lid's
  and the pedal's peak, the bin's displacement), `randomization` and `robot_start` (equal for equal seeds on any
  machine), `policy_server` (the checkpoint's folder, step and configuration), `stop_reason`.
- `policy_cameras.mp4`: the views the policy got, at its query frames.
- Physics and SONIC are not bit-reproducible: a seed run again can end differently, also on one machine. Compare
  success rates over the whole seed set, paired by seed, not single rollouts.
- A rollout that stops on an error or whose views have grey (splatless) frames is invalid: `summary.md` lists it;
  move its folder aside and run `eval_plain.sh` again, it runs that seed again. It never counts.
- A machine under load can miss SONIC's start-up deadline ("SONIC agent startup deadline exceeded": an invalid
  rollout); the tools set `HB_SONIC_STARTUP_TIMEOUT_S=600`.

## Tools

| tool | what |
| --- | --- |
| `eval_plain.sh` | the plain evaluation of a registered checkpoint: N fixed seeds from 240000, the shared queue, the summary |
| `summarize.py` | success with Wilson 95 % intervals, the stage reach, a row per rollout (`summary.json`, `summary.md`) |
| `replay_dataset.py` | dataset episodes replayed through the interface, several at a time, invalid runs run again; `summary.json`, `summary.md` |
