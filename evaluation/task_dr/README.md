# Task evaluation suites: B17 tray carry, A5 box to trolley, A29 drawer close

Policy evaluation for tasks that are plain `TaskEnv` tasks (no task-specific runner): the standard plain set and
the generalization categories of the A10 protocol (`evaluation/a10_dr`), produced by one shared generator and run
by one runner.

| Suite | Task id | Scene | Folder |
| --- | --- | --- | --- |
| B17 tray carry | `tray_carry_bar` | `office_break_bar_001` | `evaluation/b17_tray` |
| A5 box to trolley | `box_to_trolley_v2_factory` | `factory_equipment_room_001` | `evaluation/a5_box_trolley` |
| A29 drawer close | `a20_drawer_close` | `eai_room_fridge_001` | `evaluation/a29_drawer` |

## What is evaluated

| Category | Rollouts | What changes against the base (one factor per trial, on a base seed) |
| --- | --- | --- |
| `plain` | 50 | nothing: the collection configuration, seeds 2026120901..50 (not in the expert datasets) |
| `A` appearance | 100 | light 15, display-only distractors 15, floor texture 14, colour cast 14, over-exposure 14, blur + noise 14, camera pitch 14 |
| `B` spatial | 50 | wider start layout (objects and robot), its own seeds, screened on CPU (`screen.py`) |
| `C` geometry | 50 | the task object at 110 % (25) and 90 % (25); A29: the drawer starts 100 mm (25) and 220 mm (25) out |
| `D` robot state | 50 | ten initial arm postures x five seeds (`layout.robot_initial_joints_deg`) |
| `E` cross scene | 50 | A5 only: the task frame moved rigidly into six kosmo_assets rooms (`e_rooms.json`) |

`A` touches the render stage and the policy frames only; physics and the checker are unchanged.

A5 `E`: the robot start, carton and trolley move as one rigid frame (rotation about the start, then translation;
the expert's approach heading turns with it) to screened placements in six rooms of HF
`humanoid-benchmark/kosmo_assets` (rev 621c7f35), registered as `kosmo_<id>_<name>` scenes by
`evaluation/runners/task_scene_build.py` + `task_scene_collision.py` (payloads git-ignored under `assets/bundles/user/`).
A placement keeps the task footprint (0.5 m behind to 2.7 m ahead of the start, 0.8 m to either side) on mesh floor
at least 0.21 m from every obstacle, the simulator's collision boxes included (the base room has
>= 2 m). 15 rooms were screened; six are used, rows per room in `e_rooms.json` (10/10/10/10/5/5: 029, 040, 044, 051, 080, 085). B17 `E` is not
defined yet (it needs an island-height counter and a table in another room), so B17 gets 300 rollouts, A5 350.

Per task: B17 `B` = tray +-6 cm / +-25 deg, robot within 0.4 m (dataset 5 cm / 15 deg, 0.2 m; the +-20 deg start
yaw is the randomization's G1 limit). B17 `C` scales the tray with its mugs' spots and the tray lengths the checker
reads. A5 `B` = carton and trolley +-20 cm across and +-15 deg, robot +-20 cm / +-15 deg (dataset 10 cm / 10 deg);
along the walk the objects keep +-10 cm so they cannot overlap. A5 `C` scales the carton and its dimensions.

A29 (`a20_drawer_close`): the collection task's code is on the collection server only, so the task module and its configuration here are a local reconstruction from the expert dataset's metadata (HF `humanoid-benchmark/a29-drawer-close-expert-v1` @faddcdff: README, `meta/acquisition.json`, `meta/sim_episodes.jsonl`). With it the 150 dataset seeds resolve to exactly the recorded start poses (difference 0). The expert is not ported (`play_expert` raises); the runner never calls it. A29 `B` = robot +-0.40 m / +-20 deg (dataset 0.20 m / 10 deg). The cabinet is a fixed asset of the room and cannot be scaled, so A29 `C` varies the drawer's start opening (dataset 150 mm). A29 `E` is not defined yet (it needs the drawer cabinet moved into other rooms), so A29 gets 300 rollouts. Its policies train on the black-marble 30 Hz replay, rendered in a repaired kitchen (black worktop, soft fill light) that is not in this checkout's scene: until it is, the A29 policy views differ from the training views.

## Success

`evaluation/runners/task_policy_eval.py` resets exactly as the collection does (L1 + L3), hands the robot to the policy
(SONIC token 64 + INSPIRE 6 + 6, 16-row chunks at 30 Hz; head and chest views, state44, executed-action history)
and never calls the expert. Success is the task's own checker `run_reward()`, tested every 0.1 s:

* B17: tray on the booth table (inside its top by 2 cm, bottom within 1.2 cm of it), level, both mugs upright on
  it, nothing dropped, at rest and every hand link 2 cm clear over the last 0.5 s, robot standing.
* A29: the top drawer within 10 mm of closed for 0.3 s after a hand touched it, then every hand link origin 80 mm from its front panel; the other two drawers moved < 5 mm, the cabinet < 5 mm, robot standing (the dataset checker's ordered events hand_on_drawer_front -> drawer_closed -> hand_clear_of_drawer). Time limit 30 s.
* A5: carton on the trolley deck (centre over the deck, bottom within 2 cm, tilt < 6 deg, borne by the deck) with
  no hand force over the last 0.2 s, held for 0.5 s; trolley not moved; robot standing. The task's checker reads
  evidence its expert writes at its end, so the runner takes the same evidence at every check (`TASK_HOOKS`).

The episode ends at success, at the task's time limit (B17 70 s, A5 75 s), 2 s after a task object is dropped,
or when the robot falls. An infrastructure error is `status: infrastructure_error`, `success: null`: never a
failure, and re-running the same command re-runs only those.

## Run

```bash
export HB_DR_OUT=results/work/b17 HB_DR_GPUS=2,3,4,5            # short output root: unix socket paths are limited
for c in plain A B C D; do
  python evaluation/task_dr/dr_fast.py --suite b17_tray --category $c --models <Policy>/<checkpoint> --workers 4
done
python evaluation/task_dr/score.py --suite b17_tray --failures [--json scores.json]
```

`--models` takes policies registered in `evaluation/policy/<Policy>/deploy.yml` (see `evaluation/README.md`), or
keys of an optional `evaluation/<suite>/models.json`. One rollout takes about 3 to 4.5 minutes of wall time with
one rollout per GPU (first frame includes the renderer's start).

Regenerate the job files (deterministic): `python evaluation/b17_tray/gen_b17.py`, then
`python evaluation/task_dr/screen.py evaluation/b17_tray --object tray_001 --min-distance 0.9` and
`gen_b17.py B`; for A5 `gen_a5.py` (`E` from `e_rooms.json`), `screen.py evaluation/a5_box_trolley --object big_box --min-distance 0.75`.

## Checking the runner without a trained policy

`evaluation/policy/ExpertReplay` replays a recorded expert episode open loop (the rollout's seed selects the
episode of an untrimmed LeRobot export). It exercises reset, action contract, conditions and checker; it is not a
baseline, and open-loop replay is not expected to succeed reliably. `evaluation/<suite>/smoke_jobs.json` holds
one job per condition type on dataset seeds:

```bash
python evaluation/task_dr/dr_fast.py --suite b17_tray --category smoke \
    --jobs-file evaluation/b17_tray/smoke_jobs.json --models ExpertReplay/b17_p4 --workers 3
```

## Assets

Both scenes are local-only (not in `assets/distribution.json`): the scans and task objects must be present under
`assets/bundles/user/<scene>` and `assets/objects/project/...` as in the collection trees.
