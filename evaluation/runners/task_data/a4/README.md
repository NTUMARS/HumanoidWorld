# a4: take the hanging garment down from the drying rack

Follow the [G1 installation guide](../../../G1_PAIR.md) and run this diagnostic from the code root.

```bash
bash scripts/g1.sh --task a4 --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --results results/a4-check
```

This checks the interface with the A12 probe. To score A4, choose a compatible
[trained policy](../../../G1_MODELS.md#task-coverage) and use a separate results directory.
The release snapshot supplies all five E rooms. The original data collection notes below
describe the source workflow.

Task A4, "take down hanging clothes" (HF `humanoid-benchmark/task-scenes` `tasks.csv`): a garment hangs on the drying
rack by the window of the public laundry room; the robot starts near the rack, walks up to it and takes the garment
down. End: the garment off the rack and held in the hand, not dropped on the floor; the rack not knocked over.

This repository holds the task's **evaluation**: its configuration, its environment (the episode's start and the
judgement), the garment simulation and the fixed test suite. It has no scripted expert for the task: `hb smoke a4` and
`hb collect a4` do not run.

| | |
| --- | --- |
| Configuration | `configs/tasks/a4.yaml` (scene, layout, randomization, success, the ready posture) |
| Environment | `src/humanoid_newton/tasks/a4.py`, `class a4(TaskEnv)`: `reset` and `run_reward`; a task of its own, no other task's class behind it |
| Garment simulation | `src/humanoid_newton/engine/home_soft/garment.py` (one-way VBD cloth), drawn by `src/humanoid_newton/rendering/garment_display.py` |
| Test | 50 ordinary and 300 generalization rollouts ([Reproduce A4](../../../task_suites/README.md#reproduce-a4)) |
| Runner | `evaluation/runners/a4_policy_eval.py` (its docstring is the reference), `a4_gen_eval.py`, `a4_generalization.py`, `a4_gen_cameras.py`, `garment_live_cameras.py` |
| Quick start | [tools/policy_eval/README.md](tools/policy_eval/README.md) |
| Generalization cases | [Generalization tools](tools/generalization/README.md) and [case table](../../../task_suites/a4/cases_20261213.json) |
| Scene build tools | `tools/scene/` (the room's picture, collision, washer, garment file) |
| Instruction | "Walk to the drying rack by the window and take the hanging garment down." |

## The layout

Scene `sharpa90_laundry_075` (the Sharpa-90 scan 075, the public laundry room). The wall frame
(`configs/scenes/sharpa90_laundry_075.json`): origin (-5.3, -0.45), u along the washer wall, v into the room.

| | where |
| --- | --- |
| The window | On the end wall of the washer row (inner face at u -2.4), v -0.65 to 1.05, 1.0-2.3 m above the floor |
| The drying rack | The EKRAR stand (`object:project:eai_ekrar_hanging_clothes_001`, a free rigid body, 5.2 kg) at (u -1.90, v 0.35), turned as the walls: 0.5 m before the window wall, in the middle of the window |
| One garment | The green linen garment (0.29 kg) as one-way VBD cloth on the stand's hook; the stand's second garment is taken off the display by the adapter `assets/objects/project/eai_ekrar_hanging_clothes_001/EKRAR_one_garment_rigid.usda` (same body, mass and colliders) |
| The robot's start | (u -0.20, v -0.15) = world (-5.521, -0.567), yaw 165 deg: 1.75 m from the rack, facing it |
| The washer | The room's washer number 3 is an articulated asset; it stays shut and is not part of the task |

Randomization (the training data's ranges, drawn per seed): L1 the rack with its garment +-5 cm in x and y and
+-30 deg; L3 the robot's start +-15 cm in x and y and +-20 deg.

## The episode

- **Start.** `reset(seed, levels)` places the rack and the robot, brings both arms to the ready posture
  (`episode.ready_arms`: the upper arms hanging, the forearms level in front) with both hands open and the thumbs
  opposed, and stands until stable for 5 s. The episode's clock starts after that.
- **Success** (`run_reward`, judged at every frame): the garment off the rack, held by the right hand, its lowest
  point at least 5 cm above the floor, the rack within 10 deg of upright, the robot standing. The rack's displacement
  and turn are recorded with the result.
- **Rate and budget.** 30 Hz policy frames; 60 policy seconds.

## What is not physical

Say so when reporting results:

- the garment is frozen (not simulated) until a hand is within 10 cm;
- its top rides a kinematic hook rail while it hangs;
- **the grip pin**: once a closed hand encloses the cloth, the enclosed particles follow the hand. It is on in
  `configs/tasks/a4.yaml`, as in the training data; the runner's `--grip-pin off` runs without it;
- a cloth particle inside a hand's collision hull is put back outside it;
- the cloth does not push back on the robot or the rack (one-way coupling).

A seed run again can end differently: GPU physics and SONIC are not bit-reproducible, and the grasp decides the
episode in a few frames. Compare success rates over the whole seed set, paired by seed.

## The scene's files

| File | From |
| --- | --- |
| `assets/scenes/project/sharpa90_laundry_075/` (manifest, `collision.usda`) | `tools/scene/build_scene.py` from the scan; git files |
| `assets/articulated/project/sharpa90_laundry_washer_001/` | `tools/scene/build_washer.py`; git files |
| `assets/objects/project/sharpa90_laundry_garment_001/GreenLinen.npz` | `tools/scene/build_garment.py`; git file |
| `assets/bundles/user/sharpa90_laundry_075/background_clean.usdc` (the room's picture, 193 MB) | built once per checkout by `tools/scene/build_clean_visual.py` from HF `humanoid-benchmark/task-scenes` `scenes_clean/075` (pinned revision and SHA-256); not in git |
| The drying rack's package | `bash install.sh` (`assets/distribution.json`) |
