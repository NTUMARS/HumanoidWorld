# a9: pedal press

Follow the [G1 installation guide](../../../G1_PAIR.md) and run this diagnostic from the code root.

```bash
bash scripts/g1.sh --task a9 --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --results results/a9-check
```

This checks the interface with the A12 probe. To score A9, choose a compatible
[trained policy](../../../G1_MODELS.md#task-coverage) and use a separate results directory.
The release snapshot supplies all five E rooms. The original data collection notes below
describe the source workflow.

Task page for a9: the robot walks up to a closed pedal bin, stands with its left foot in line with the pedal, keeps its
balance and presses the pedal until the lid opens.

| | |
| --- | --- |
| Goal | Start: the bin closed, the robot empty-handed. Walk up to the pedal bin, stand with the left foot in line with the pedal, press it; the lid reaches **45 deg**. The episode ends with the foot on the pedal and the lid open |
| Id | `a9` (some task lists number it A5; the catalog and the HF datasets use `a9`, e.g. `a9-pedal-open-expert-v1`) |
| Files | [configs/tasks/a9.yaml](../../../../configs/tasks/a9.yaml), [src/humanoid_newton/tasks/a9.py](../../../../src/humanoid_newton/tasks/a9.py) (`class a9(b6)`: b6's stance corrections, foot alignment and press reference reused), tools in [tools/](tools/) |
| Scene | `eai_room_fridge_001` with the EKO pedal bin floating as in b6; no cart, no waste; b6's physics profile (`eai_fridge_pico_collection_sole_outline`) |
| Policy evaluation | `evaluation/runners/a9_policy_eval.py` behind the project's policy interface; quick start [tools/policy_eval/README.md](tools/policy_eval/README.md). a9 never uses the hands, so a policy with a min/max state normalizer needs the project's state mask in its deploy entry (`state_mask_span`). The interface holds no model. The [asset layout](../../../assets/humanoidworld.layout.json) identifies the cleaned scene files. |
| Generalization suite | [Case definitions](../../a9_generalization.py) and [runner](../../a9_gen_eval.py) for seeds 250000-250299. The 300 trials cover appearance (100), layout (50), bin size (50), initial arm pose (50) and background (50). See the [case table](../../../task_suites/a9/cases_20261212.json) for individual settings. |
| Unified interface | **`evaluation/task_suites/run_suite.py --task A9`** ([Reproduce A9](../../../task_suites/README.md#reproduce-a9)): the fixed table `evaluation/task_suites/a9/cases_20261212.json` (ordinary 50: seeds 240000-240049; generalization 300: 250000-250299), inference seeds 42-391, `seeds.json`, `evaluation_protocol.json`; the runner is `evaluation/runners/a9_gen_eval.py --case-id`. |

## Run

```bash
bash scripts/hb.sh check a9                                   # CPU
bash scripts/hb.sh smoke a9 --seed 1 --levels L3 --record     # one episode, about 2.5 min
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/a9_metrics.py evaluation/runners/task_data/a9/<run>          # measured flaws
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/splat_check.py <run>/episode                # gray frames
bash evaluation/runners/task_data/a9/tools/replay.sh <run>/episode             # pure token replay of the recorded action
bash scripts/hb.sh smoke a9 --seed 2004 --levels L1+L3 --record   # with the dataset's randomization
bash evaluation/runners/task_data/a9/tools/round.sh <tag> <first seed> <attempts>  # one collection round, detached: data/a9_<tag>/
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/screen.py data/a9_<tag>/a9/demo_randomized   # the passes
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/a9_pauses.py data/a9_<tag>/a9/demo_randomized    # where each episode stands still
```

## The episode

- **Reset** (not recorded, `a9.reset`): the robot is set down at its randomized pose and the bin at its place; both
  arms go to the ready posture (`start_upper_body`: b6's `real_arms` start medians) with the thumbs opposed; the robot
  then stands until it has been **stable for 5 s without a break** (`real_arms.ready_stable_s`: thumbs, arm and leg
  joints, pelvis speed and turn under their limits in every control period, one unchanged command; at most 15 s, then
  a notice). Frame 0 comes after that, so a recorded action can be replayed from the same state.
- **Randomization** (one value per item per episode): L3 robot start x and y +-30 cm, heading +-20 deg about
  [-3.189, -1.85], 180 deg (needs `runtime/task_randomization.py` `LIMITS['robot_xy_m']` 0.30); L1 the bin anywhere
  in the +-15 cm square about its layout place where it overlaps no other collider (`expert.bin_place`,
  `a9._bin_overlap`, 0.5 mm clearance, redrawn up to 50 times; in practice the half of the square away from the wall
  behind it), no turn. Recorded as `randomization.values.L1.garbage_bin`.
- **Success** (`a9.run_reward`): the lid at least 45 deg for 1 s without a break up to the last frame; the pedal at
  least 10 deg down with the left foot on it; the bin's root within 5 mm of its start (the policy evaluation allows
  5 cm); standing; the pelvis slower than 0.1 m/s.

## The expert

1. `walk_to_bin`: one straight planner walk at 0.4 m/s from the randomized start to the stop point, **facing the
   stance heading from the first command** (`bin_walk.face_travel` false, `a9._walk_way`): the heading error only
   shrinks, an offset start is walked off on the diagonal with forward strides, the bin stays in view of the head and
   chest cameras. Arms held; stopped on the stance's line 14.5 cm before the stance (`bin_stance.coast_m` less
   `bin_walk.aim_past_m`); SONIC ends on the step it is in. `a9._stand_still` waits for the legs and pelvis (0.1-0.9 s)
   before the stance is measured. All world targets move with the bin's measured place (`a9._bin_offset`).
2. Press (`settle` .. `hold`, streamed whole-body motion): b6's `step_reference` from the measured stance with a9's
   targets: the ankle target 16 cm past the landing (SONIC's shortfall), a heel line that lands the toe on the pedal's
   middle under SONIC's sideways response (0.70 of the reference's shift, 6.8 cm to the left), no torso turn, the
   weight fully onto the support foot before the lift (`shift_fraction` 1.1 over 0.7 s), a 0.14 / 0.10 m swing with
   the knees kept bent (`knee_min_rad` 0.2). Solves are ranked for smoothness (`a9._step_reference`). One press: a miss
   ends the attempt (`retries` 0).
3. End: 2.3 s (`success.hold_s` 1.0 + `press.hold_margin_s` 1.3) after the lid passed 45 deg under the foot, the pelvis
   still; nothing is stepped after, so the last recorded state is the held press.

### Differences from b6, and why

b6's stance and press are for dropping waste: the body stands before the bin so the right hand reaches over it.

| b6 | problem in a9 | a9 |
| --- | --- | --- |
| Stance at 178 deg with the left ankle 7.5 cm south of the pedal's middle; the reference shifts the foot 13.7 cm sideways and turns the pelvis 17 deg | SONIC followed only part of the shift; pelvis yaw rate 68-75 deg/s | Walk line y -1.85: the left foot's track on the pedal, the support foot beside the bin; `torso_turn_rad` 0 |
| Support ankle limited behind x -4.66 | Shuffled both feet; the press landed short and beside the pedal | No limit (the support foot is beside the bin); `along_tol_m` 0.10 |
| `settle_s` 0.25 after the stop, then measure | Measured while the pelvis still coasted | `a9._stand_still`: legs and pelvis still for 0.1 s (at most 1.2 s) before measuring and planning |
| `coast_s` 0.8 | Stopped 0.29 m before its aim | Fixed stop distance (`coast_m`), aim 5 cm past the stance |
| Follow the solve nearest its foot goal | A solve 9.7 cm off with a 0.64 rad knee jump at touch-down | Followed, then smooth up to the end of the hold, then nearest |
| Fixed heel line | The ankle drifted 5.8 cm outwards | Line from the measured ankle: y + (pedal middle - y + 0.058) / 0.87 |
| `shift_fraction` 0.6 over 0.4 s | The support foot hopped inwards | 1.1 over 0.7 s: the pelvis over the support ankle at touch-down |
| Swing 0.20 / 0.16 m | From a9's stance SONIC lifts the ankle 19-24 cm and the support foot slides | 0.14 / 0.10: the ankle rises 11-12.5 cm |
| `yaw_tol_deg` 3 | An in-place turn for 5.8 deg shuffled 1.4 s | 8: the press is planned from the measured heading in world coordinates |

### Known behaviour

- The bin moves about 1-4 mm in every press: the toe meets the bin's front wall at the end of its swing.
- The stop at a fixed distance takes the gait's phase as it comes. Feet-together stops pass most often; stops with the
  left foot ahead or 14-24 cm behind, stops past the stance and a left foot north of the pedal's middle are the main
  losses. About half of the attempts pass the screen (111 of 200 in the dataset production).
- The longest pause during the action is about 0.5 s (SONIC's settling after its last step and the slow start of the
  weight shift); there is no whole-body pause of 1 s.

## The dataset

`data/a9-pedal-open` of the public dataset `ntumars/HumanoidWorld` (`evaluation/train.py --task a9 --fetch-only`,
no login): 100 episodes chosen from the screen's passes (the start within b6's
7 deg of the ready posture, then the shortest pauses), in b6's LeRobot v2.1 layout (`data/`, `videos/` ego and chest,
`sim/`, `extras/left/`, `meta/`, `reproduce/`, card). Episodes are cut after the first 10 still frames on the pedal
with the lid open (`tools/end_crop.py`); nothing inside an episode is removed. The stall trim ([training/stall_trim](../../../../training/stall_trim/README.md)) is applied
to it. `tools/pack_dataset.py` builds and validates the package.

## Tools

| tool | what |
| --- | --- |
| `tools/a9_metrics.py` | The measured flaws of a recorded episode or run (walk, stance, press, landing, lid, slide, bin, floor); `--table` |
| `tools/splat_check.py` | Per-frame missing-splat check of the two dataset views; looks for one flat gray level (the light wall the chest camera faces is not flagged) |
| `tools/token_replay.py`, `tools/replay.sh` | Pure replay audit: the task is reset again with the episode's seed (the 5 s of stable standing included) and the recorded token and measured hands drive SONIC open loop; the task's reward judges it |
| `tools/round.sh` | One collection round, detached (`hb collect a9 demo_randomized`, levels L1+L3) into `data/a9_<tag>/`, the task file copied beside it, the log ending with `DONE` |
| `tools/screen.py` | Screen of recorded episodes (one press, no corrective motion, support foot slide at most 3 cm, the foot on the plate, lid, bin, floor, yaw rate, stable 5 s before the recording, the walk's heading at most 10 deg further from the stance heading than at the start or past it). PASS or the failed criteria per episode |
| `tools/assemble.py` | The screen's passes of one or more rounds linked into one run directory (`episodes/<seed>`, `seed.txt`, `passes.json`) for `hb render --run-dir` and `hb export --run-dir` |
| `tools/end_crop.py` | Cut an episode after the first 10 still frames on the pedal with the lid open (records and every view's video) into a cropped run for `hb export`; `--annotate` writes the cuts into the dataset's `meta/` |
| `tools/pack_dataset.py` | `select`: the episodes of the release; `pack`: everything b6's dataset holds beside the export (third-person extras, `stats.json`, `cutpoints.jsonl`, review and approval records, `reproduce/`, the card, `payload_sha256.json`) and the validation of every row and video |
| `tools/a9_pauses.py` | Where a recorded episode stands still (whole-body pause: every joint within 0.12 rad, pelvis, torso and wrists within 2 cm, bin within 2 mm, lid and pedal within 0.004 rad): the start's standing, the longest pause during the action, the stillness of the hold. Measures only |
| `tools/policy_eval/` | Closed-loop policy evaluation: `eval_plain.sh` (fixed seeds 240000 up through `evaluation/eval_queue.py`), `replay_dataset.py` (dataset episodes through the interface), `summarize.py`; [README](tools/policy_eval/README.md) |
| `tools/generalization/` | `scaled_bin.py` (C: the bin x1.15 / x0.85 derived at run time), `place_kosmo.py` (E: placement search on the Kosmo environment meshes), `check_kosmo.py` (E: checks that the captures are installed; the asset library installs them), `write_suite_cases.py` (the fixed suite's case table for `evaluation/task_suites/a9/`), `preview.py` and `third_person.py` (previews and stills of every variant) |

## Open

- The shared cap `LIMITS['robot_xy_m']` in `runtime/task_randomization.py` is 0.30 for this task's +-30 cm.
- The shared press lives in `tasks/b6.py`; a9 derives from the b6 class.
