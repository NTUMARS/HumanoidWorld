# a4 generalization suite: tools

> **Public G1 evaluation.** Follow the [G1 guide](../../../../../G1_PAIR.md) and use
> `bash scripts/g1.sh` with an explicit policy. It uses shared host loopback by default.
> The commands below describe standalone tools. Their optional isolation and stopping rules
> apply to the individual examples.

The [case definitions](../../../../a4_generalization.py) specify what changes for seeds 235000-235299.
The [runner](../../../../a4_gen_eval.py) uses the [camera renderer](../../../../a4_gen_cameras.py).
Each variant was previewed for one second of policy time. The [fixed case table](../../../../../task_suites/a4/cases_20261213.json)
contains 300 generalization cases across five categories. [write_suite_cases.py](write_suite_cases.py) generates it.

## Run

```bash
export PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation
# one rollout (its own loopback for SONIC's DDS)
bwrap --dev-bind / / --unshare-net -- .venv_sim/bin/python evaluation/runners/a4_gen_eval.py \
    --policy ACT_A4/a4v2_b256_s6000 --seed 235000 --output <dir>
# many: the shared queue, one line "<policy> <seed> <name>" per rollout in <out>/runs.txt
PYTHONPATH=src:evaluation .venv_sim/bin/python evaluation/eval_queue.py --out <out> --workers 3 \
    --runner 'evaluation/runners/a4_gen_eval.py --policy {policy} --seed {seed} --task-text {task} --output {output}' \
    --task 'Walk to the drying rack by the window and take the hanging garment down.'
```

A seed in 235000-235299 picks its case; `--gen-case CATEGORY/KIND/VARIANT` forces one on another seed (previews); a
plain seed (230000-230099) runs `a4_policy_eval.py` unchanged. `--prepare-inputs` builds the floor textures and the
scaled garments once. E needs the five environments' captures, installed with the asset library (`scripts/g1.sh --download`).

## Files

| File | What it does |
| --- | --- |
| `preview.py` | every variant once through the real runner for one policy second; `--collect` keeps the first policy frame (head, chest) of each and writes `index.json` |
| `third_person.py` | third-person stills of a run at the policy's frame 0 (overview, rack; `robot`: from the front) |
| `render_probe.py` | the policy views of one recorded frame rendered again with render-stage conditions (floor, camera pitch, a kosmo environment): a look in 25 s, no simulation |
| `scaled_garment.py` | C: the garment's physics file scaled, derived into `cache/scaled_assets` (`--check`: its size, mass and the rack's tubes) |
| `wake_test.py` | C: the (scaled) garment woken with no hand near and simulated 3 s: how far it moves from its hang |
| `place_kosmo.py` | E: the placement of a4's footprint in each Kosmo environment -> `evaluation/task_suites/a4/kosmo_placements.json` |
| `write_suite_cases.py` | the suite's versioned case table (50 ordinary + 300 generalization) from `a4_generalization.PIPELINE` -> `evaluation/task_suites/a4/cases_20261213.json` |
| `check_kosmo.py` | E: checks that the captures of `a4_generalization.E_SCENES` are installed (the asset library installs them) |
| `room_plan.py` | the training room's plan from its collision file, in the wall frame (the free floor: B's ranges, A2's places) |
| `evaluation/task_suites/a4/kosmo_placements.json` | E: the 18 placed environments (of 24; the training room is excluded) and the 6 without room (beside the suite's case table, as A1's and A9's) |

## Findings worth knowing

- **A3, the floor overlay darkens the whole image unless it casts no shadow.** The scene's dome light also reaches the
  room from below; b6's overlay quad (used by b6, b1, A1 and a9) cuts that off. In this room the chest view's wall fell
  from 133 to 84 of 255 (the same quad 0.5 m under the floor: 94); with `primvars:doNotCastShadows` it is 133, the
  plain render's value. In a9's previews the same effect is about 20 % (chest top band 129 -> 104): its suite still
  uses b6's overlay as it is. a4's overlay casts no shadow and stands 4 cm above the floor (the scan's tiles and mats
  show through a lower one).
- **C1, the larger garment's hem comes down to the success line (kept).** The suite uses
  main's factors, x1.15 and x0.85 (A18, A1, A8, a9). The task's success needs the held garment's lowest point at least
  5 cm off the floor; at the end of the 100 training episodes it is 18.4-27.2 cm (median 21.9). Held at the trained
  height, the x1.15 garment's lowest point is 2.3-9.3 cm above the floor and the x0.85 garment's 34.4-35.9 cm (five
  demonstrations each). So with x1.15 a policy that holds the garment at the trained height can fail
  C1 on the hem alone; x1.10 would keep every hold above the line (6.5-15.7 cm). ACT (a4v2_b256_s6000) closed loop
  on seed 230000, one run each: x1.15 and x0.85 both fail at the 60 s budget (valid, no grey frame).
- **The registered garment is not at rest when it wakes.** Woken with no hand near, it moves 6.6 cm on average
  (10.6 cm at most) within 3 s and its hem comes down 5 cm; the scaled garments move as much for their size (x1.15:
  7.1 / 11.9 cm, x1.10: 6.0 / 9.8 cm, x0.85: 6.1 / 9.2 cm). The hang in the file was settled in b7's prototype, with other contact settings
  than this runtime's.
- **The office chair of b6's distractor sets does not fit this room** (0.86 x 0.96 m; the free floor beside the walk
  is 0.65 m wide): a4's three sets use the hamper, the side table and the two totes.
- **E:** 01 (the EAI apartment), 05, 08, 18, 19 and 22 have no clear 2.65 x 1.7 m; the five in use are a9's five.
