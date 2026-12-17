# a4 closed-loop policy evaluation: tools

> **Public G1 evaluation.** Follow the [G1 guide](../../../../../G1_PAIR.md) and use
> `bash scripts/g1.sh` with an explicit policy. It uses shared host loopback by default.
> The commands below describe standalone tools. Their optional isolation and stopping rules
> apply to the individual examples.

The evaluation of a learned policy on task a4 (walk to the drying rack by the window and take the hanging garment
down; scene `sharpa90_laundry_075`) in the environment the training data were collected in: the task's own reset,
randomization, controller, garment runtime and reward (`configs/tasks/a4.yaml`, `src/humanoid_newton/tasks/a4.py`),
behind the project's policy interface ([evaluation/README.md](../../../../../README.md)): a registered
policy served by `evaluation/serve_policy.py`, rollouts queued by `evaluation/eval_queue.py`.

| | |
| --- | --- |
| Runner | `evaluation/runners/a4_policy_eval.py` (its docstring is the reference): closed loop, and the replay of a dataset episode |
| Start | `reset(seed, L1 + L3)`: the rack with its garment +-5 cm in x and y and +-30 deg, the robot's start +-15 cm in x and y and +-20 deg (the production's ranges); ready posture, hands open with the thumbs opposed, stable standing for 5 s; then the policy's frame 0. The same seed gives the same start as a collected episode of that seed |
| Rate | 30 Hz policy frames (`frame_fps` 30, the dataset's); one query every 12 frames; each 20 ms SONIC tick takes its frame's row |
| Observation | head (`ego_view`) and chest views, 640 x 480, the project's splat profile and the mounts' colour LUT as the dataset videos, the room's cleaned picture (v2's), the garment drawn from the live cloth (`evaluation/runners/garment_live_cameras.py`); state44; the executed rows |
| Action | action76: SONIC motion token 64 + the commanded INSPIRE openings 6 + 6 (contract `g1_sonic_cmd`) |
| Grip pin | as the task's configuration has it (on): the environment the data were collected in. `--grip-pin off` (`PIN=off` for `eval_plain.sh`) runs without it, the rule for policy evaluations; see the runner's docstring |
| Success | the task's `run_reward`, judged at every frame, ending the episode: the garment off the rack, held by the right hand (the grip pin), its lowest point at least 5 cm above the floor, the rack within 10 deg of upright, the robot standing |
| Budget | 60 policy seconds (the standard pipeline's; the training episodes take 10-14 s) |
| Plain seeds | 230000 up (the collections used 1000-1191 and 2000-2383): 230000-230049 are the standard pipeline's plain 50, 230000-230099 the extended 100 |
| Sampling seed | seed x 100000 + frame, or `--inference-seed` (one seed on every query: the fixed suites' rule). A policy that does not sample (ACT decodes from the zero latent) gets the same request from both |
| Stage events | `garment_woke`, `hand_at_garment`, `garment_enclosed`, `garment_pinned`, `garment_off_rack`, `garment_held_off`, `success`; `garment_on_floor`, `rack_fallen`, `robot_fell` |

## Reproduce

From the repository root. `P` is the policy under test, `<Policy>/<checkpoint>` as registered in
`evaluation/policy/<Policy>/deploy.yml` ([evaluation/README.md](../../../../../README.md)). A baseline with
the min/max state normalizer (ACT, FM-DiT, ...) needs the project's state mask in its deploy entry's `config`
(`state_mask_span: 0.02`, the official evaluation setting): the left hand never moves in a4, so its
6 measured dims are near-constant in the training data.

1. **Code.** The task (`configs/tasks/a4.yaml`, `src/humanoid_newton/tasks/a4.py`: the episode's start and the
   judgement, on the garment runtime `engine/home_soft/garment.py`; no scripted expert), the runner
   (`evaluation/runners/a4_policy_eval.py`, `garment_live_cameras.py`, `rigid_live_cameras.py`) and these tools.
   `bash scripts/hb.sh check a4` (CPU) loads the task.
2. **Scene.** `sharpa90_laundry_075`: the collision, the washer and the garment are git files, the EKRAR stand comes
   with `bash install.sh`, and the room's cleaned picture is built once per checkout
   (`evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py --fetch`, then without the option; the commands are in
   [evaluation/task_suites/README.md](../../../../../task_suites/README.md#reproduce-a4)).
3. **Policy.** Register the policy under test with its checkpoint path and Python
   (`evaluation/policy/<Policy>/deploy.yml`). Contract: action76 with the commanded hands (`g1_sonic_cmd`), state44,
   the head and chest views, 30 Hz.
4. **The interface's check with the training data** (about 1 minute an episode; `--no-views`: the action side only,
   2 GB of GPU memory a lane; with views about 2.5 GB and 1 GB for the policy server):

   ```bash
   .venv_sim/bin/python evaluation/runners/task_data/a4/tools/policy_eval/replay_dataset.py --dataset <a4 dataset> \
       --output data/eval/a4/replay/check --episodes 0-9 --lanes 2 --policy $P
   ```

   Each episode is reset with its own seed and its recorded rows drive the robot open loop, as a policy's rows would.
   `summary.md`: whether the reset drew the dataset's start, the deviation from the recorded states, the rendered
   views against the dataset's video frames, the policy asked in shadow with the interface's observation and with the
   dataset's (both errors must be alike), and how many reproduce the success open loop.
5. **The evaluation.** The standard pipeline's 350 rollouts (plain 50 + generalization 300) run as the fixed suite
   `python -m evaluation.task_suites.run_suite --task A4`
   ([Reproduce A4](../../../../../task_suites/README.md#reproduce-a4)). This task's own tool runs N plain
   seeds as one detached job with a summary:

   ```bash
   bash evaluation/runners/task_data/a4/tools/policy_eval/eval_plain.sh $P 10      # N rollouts, seeds 230000 up; 2 at a time
   cat data/eval/a4/$P/plain10/summary.md                          # when chain.log ends with EVAL_DONE
   ```

   One rollout by hand, to check the setup first:

   ```bash
   bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \
     PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \
     .venv_sim/bin/python evaluation/runners/a4_policy_eval.py --policy '$P' --seed 230000 --output data/eval/a4/check_s230000'
   ```

## What to compare

- `runs.txt` (the seeds), each rollout's `policy_result.json`: `success`, `stages`, `checks_at_end`, `task` (the
  nearest a hand came to the garment, the rack's displacement and tilt, the pinned particles), `grip_pin`,
  `randomization` and `robot_start` (equal for equal seeds on any machine), `policy_server` (the checkpoint's folder,
  step and configuration), `stop_reason`.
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
| `eval_plain.sh` | the plain evaluation of a registered checkpoint: N fixed seeds from 230000, the shared queue, the summary |
| `summarize.py` | success with Wilson 95 % intervals, the stage reach, a row per rollout (`summary.json`, `summary.md`) |
| `replay_dataset.py` | dataset episodes replayed through the interface, several at a time, invalid runs run again; `summary.json`, `summary.md` |
