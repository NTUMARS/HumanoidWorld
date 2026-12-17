# A3, A7, A1, A9, A4, A11, A12 and B1 evaluation

> **Current G1 entry point.** Use the [two-checkout guide](../G1_PAIR.md) and
> `bash scripts/g1.sh` for the public suite. The official base snapshot includes A2, A11 and A12
> weights and the shared A3/A7 kitchen scene. The source downloads and standalone commands below
> document individual workflows. Skip them when using the standard installation.

See [A11 cabinet to window table](a11/README.md) and [A12 parcel evaluation](parcel/README.md)
for their case counts, budgets and shared queue commands.

A3, A7, A1, A9 and A4 use the project SONIC executable, the common policy registry and
`evaluation/eval_queue.py`. The current budgets are 30 seconds for A3 and A7, and 60 seconds for
A1, A9 and A4. These tasks use 30 Hz policy frames. RGB is
supplied to the policy during execution. The queue saves complete trajectories
and does not export videos.

Each task has 50 ordinary cases and 300 generalization cases (A: 100,
B–E: 50 each). Every model uses the same cases. Inference seeds are 42–91
for ordinary and 92–391 for generalization. Shards and retries preserve those
assignments. A7 ordinary fixtures use the versioned historical 50 starts.
E cases preserve robot-to-target relative pose for the sampled initial state.

## Standalone installation from source

1. Install the simulator, assets and standard SONIC using the repository's
   `install.sh` and the evaluation instructions in `evaluation/README.md`.
2. Download the A7 cabinet asset from the benchmark asset dataset and generate
   its evaluation variants:

   ```bash
   hf download humanoid-benchmark/humanoid-benchmark-assets \
     assets/articulated/project/lower_cabinets_left_3/b10_right_hinge_100deg.usda \
     --repo-type dataset --revision 533b2b73817e63ef14c04ec7089912d6bcb3ae5a --local-dir .
   .venv_sim/bin/python -m evaluation.task_suites.a7.door_geometry
   ```
3. Fetch the task's assets, checkpoints and (A3) cases with one command. It
   reads the task configuration (`configs/tasks/a3.yaml`, `configs/tasks/a7.yaml`,
   below) and needs read access to the `humanoid-benchmark` organization on the
   Hugging Face Hub (`hf auth login` or `HF_TOKEN`):

   ```bash
   .venv_sim/bin/python -m evaluation.task_suites.prepare --task A3 \
     --inputs "$INPUTS/a3" --models "$MODELS" --family ode --family flash
   .venv_sim/bin/python -m evaluation.task_suites.prepare --task A7 \
     --models "$MODELS" --family groot
   ```

   Missing assets come from the pinned asset dataset and must match
   `training_asset_hashes.json`; files already present are not replaced.
   Checkpoints land in `$MODELS/<family>/<revision>/<prefix>` as pinned in
   `checkpoints_20261128.json` (`--family all` for every model). For A3 the 350
   case archives are compiled into `$INPUTS/a3` from the training dataset's
   recorded start. A7 runs from its reference in this repository.
4. Build the E rooms (generalization category E, both tasks) from the pinned
   Kosmo captures of `humanoid-benchmark/kosmo_assets`
   (`E_SCENE_TRANSFER.md`); each crop is checked against the committed record:

   ```bash
   .venv_sim/bin/python -B -m infra.assets.build_eval_kosmo_rooms
   ```
5. Register each checkpoint with `register_checkpoint` (below).
   Use the adapter's own Python and upstream runtime as documented in
   `evaluation/README.md`. Register checkpoints before starting a batch.

## Task configuration: one shared scene, then each task's settings

The scene is built in two layers (`evaluation/task_suites/task_config.py`):

1. **Shared initial scene**, `configs/tasks/eai_kitchen_initial_scene.yaml`:
   the EAI kitchen (room scan and background, lighting, refrigerator,
   cabinets, glass doors) as recorded in one published start archive, pinned
   by dataset revision and SHA-256 (episode 0's
   `sim/start/.../initial_scene.tar.gz` of
   `humanoid-benchmark/a3-fridge-open`). A3 and A7 use the same one.
2. **Task configuration**, `configs/tasks/a3.yaml` and `a7.yaml`: only what the
   task changes on top of it.

| Field | Meaning |
| --- | --- |
| `initial_scene` | The shared scene file above |
| `scene_id` | The task's scene name (`b4_fridge_open`, `b10_cabinet_close`) |
| `layout.robot_start` | The robot's nominal base pose; the cases' offsets act around it |
| `layout.fixed_objects` | Overrides of the shared fixtures by name, any field (pose, asset, door adapter, joint behaviours, initial joint angles); `remove: true` drops one, a new name adds one. A3 has none; A7 sets its cabinet's 100-degree right hinge and catch |
| `initial_state` | The task's recorded start: physics settings, SONIC neutral reference, door flow, the robot's recorded pose. A3: the same published archive; A7: `reference/a7` in this repository |
| `downloads` | The asset dataset revision and file patterns, and the checkpoint list |

The committed values reproduce the recordings: compiled this way, all 350 A3
case archives are byte-identical (on Linux) to those compiled from the
retained initialization archive, and the A7 execution has the same content as
the reference.

To evaluate in another layout, copy the task file, edit `layout`, and pass the
copy to every command with `--task-config` (A3: `prepare` or `compile_case`,
then `run_suite`; A7: `run_suite`). The generalization conditions then act on
top of the edited scene. Case receipts and `evaluation_protocol.json` record
the SHA-256 of the scene fields and the pinned shared scene, and `run_suite`
refuses A3 cases compiled from a different configuration. On a host without
Hub access, `HB_INITIAL_SCENE_ARCHIVE=<local copy>` supplies the shared
archive (its SHA-256 is still checked); `compile_case --source <archive>`
supplies a local recorded start.

## Reproduce the A7 GR00T baseline

Run from the checkout root. The GR00T runtime is the Isaac-GR00T source at
`7aa0bca`. Use its evaluation Python and the local HF Hub cache containing
Cosmos Reason2-2B revision `9ce19a195e423419c349abfc86fd07178b230561`.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/evaluation:$PWD/whole_body_controller:$PWD/whole_body_controller/external_dependencies/unitree_sdk2_python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
policy=$(.venv_sim/bin/python -m evaluation.task_suites.register_checkpoint \
  --task A7 --family groot --model-root "$MODELS" --python "$GROOT_PYTHON" \
  --runtime "$GROOT_RUNTIME" --hf-hub-cache "$HF_HUB_CACHE")
CUDA_VISIBLE_DEVICES=0 .venv_sim/bin/python -m evaluation.task_suites.run_suite \
  --task A7 --suite ordinary --case-range 1:3 --policy "$policy" \
  --out "$RESULTS/a7-smoke" -- --workers 2 --stagger-s 8
```

The G1 wrapper defaults to shared host loopback. To select the same mode for the standalone queue
above, export `HB_ROLLOUT_WRAPPER=env` before starting it. Workers receive separate DDS domains and
controller ports. Without an explicit setting, the standalone queue uses `bwrap` when installed or
`evaluation/netns.sh` otherwise. See [controller networking](../G1_PAIR.md#controller-network) for
the probe and optional isolation.

Omit `--case-range` for all 50 ordinary cases. Use `--suite generalization` to run
A–E and `--category` to select one category. Repeat `--policy` to use the same
starts for several models. `--prepare-only` writes seeds and the run list
without loading a model.

## Reproduce A3

`prepare --task A3 --inputs "$INPUTS/a3"` (install step 3) compiles the case
archives; `compile_case --suite all --output-dir <dir>` does the same alone.

```bash
policy=$(.venv_sim/bin/python -m evaluation.task_suites.register_checkpoint \
  --task A3 --family ode --model-root "$MODELS" --python "$BASELINE_PYTHON")
.venv_sim/bin/python -m evaluation.task_suites.run_suite \
  --task A3 --suite ordinary --policy "$policy" \
  --input "$INPUTS/a3" --out "$RESULTS/a3-ode" -- --workers 4
```

Use `register_checkpoint --task A3 --family flash` or `--family ode` with the
model root and baseline Python to register the FLASH or ODE-MLP checkpoint.

## Reproduce A1

A1 (bread into the microwave, `a1`) uses the same queue, run lists, inference seeds (42–91 ordinary,
92–391 generalization), `seeds.json` and `evaluation_protocol.json`. Its cases are the versioned table
`a1/cases_20261212.json`: 50 ordinary (scene seeds 230000–230049) and 300 generalization (A 100, B–E 50 each, scene
seeds 260000–260299). Its runner is the task's evaluation script `evaluation/runners/a1_gen_eval.py --case-id`, run as a
script by the queue. The runner checks each case against `evaluation/runners/a1_generalization.py`, then applies it. The
budget is 60 s (expert episodes average 25.8 s after the stall trim). The policy starts after the reset settles to the
dataset's start arms. Details and the case definitions are in
[the A1 generalization rules](../runners/a1_generalization.py) and [case table](a1/cases_20261212.json).

E renders five kosmo_assets environments, 10 cases each (`a1_generalization.E_SCENES`: 02 home, 11 industrial room,
12 office, 14 market, 20 screening room), at the placements in `a1/kosmo_placements.json`. That file places the 17 of
the 25 that hold the A1 footprint clear of furniture (its `unplaced`: the seven that do not;
`01_EAI_single_room_apartment` is the training room). Download the five full captures at the pinned revision:

```bash
hf download humanoid-benchmark/kosmo_assets --repo-type dataset \
  --revision dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6 --local-dir "$KOSMO" \
  --include "environments/02_Kosmo_multi_room_residence/gaussian.usdz" \
    "environments/11_002_industrial_equipment_room/gaussian.usdz" \
    "environments/12_003_open_plan_office/gaussian.usdz" \
    "environments/14_047_fresh_produce_market/gaussian.usdz" \
    "environments/20_051_tiered_screening_room/gaussian.usdz"
```

Put the ACT checkpoint and the baselines Python at the paths of `ACT/a1_b512_s4000` in
`evaluation/policy/ACT/deploy.yml`, then run from the checkout root:

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/evaluation:$PWD/whole_body_controller:$PWD/whole_body_controller/external_dependencies/unitree_sdk2_python"
.venv_sim/bin/python -m evaluation.task_suites.run_suite --task A1 --suite all \
  --policy ACT/a1_b512_s4000 --input "$KOSMO" --out "$RESULTS/a1-act" -- --workers 4 --stagger-s 50
```

Before the queue starts, `run_suite` does three things:
- checks the bread assets and the selected kosmo captures (`preflight_assets.py --task A1`);
- builds the generated inputs once: floor textures and scaled bread visuals;
- hashes the sources and captures into `evaluation_protocol.json`.

`--input` is only needed when E cases are selected.

## Reproduce A9

A9 (walk to the pedal bin and open its lid with the left foot, task `a9`, scene `eai_room_fridge_001`) runs as A1:
the same queue, run lists, inference seeds (42–91 ordinary, 92–391 generalization), `seeds.json` and
`evaluation_protocol.json`. Its cases are the versioned table `a9/cases_20261212.json`: 50 ordinary (scene seeds
240000–240049, the training randomization only) and 300 generalization (A 100, B–E 50 each, scene seeds
250000–250299). Its runner is the task's evaluation script `evaluation/runners/a9_gen_eval.py --case-id`, run as a script by
the queue; it checks each case against `evaluation/runners/a9_generalization.py`, then applies it. The budget is 60 s
(expert episodes take 6–9 s). The policy starts after the reset stood stable for 5 s in the ready posture. Success:
the lid at least 45° open for 1 s on the pedal pressed by the left foot, standing still, the bin within 5 cm of its
start. The interface and its checks are in
[the A9 evaluation guide](../runners/task_data/a9/tools/policy_eval/README.md).
See the [A9 case table](a9/cases_20261212.json) for seeds and generalization settings.

Everything the test needs is in this repository and on Hugging Face; the policy under test is yours (any policy
registered in `evaluation/policy/`, [evaluation/README.md](../README.md)):

| What | Where |
| --- | --- |
| Task, runner, suite | this repository (`configs/tasks/a9.yaml`, `src/humanoid_newton/tasks/a9.py`, `evaluation/runners/a9_*.py`, `evaluation/task_suites/a9/`) |
| Scene `eai_room_fridge_001` and the pedal bin | `bash install.sh --scene eai_room_fridge_001` (the pinned files of `assets/distribution.json`; the bin's MJCF and display are git files). No other asset: C derives its ×1.15 / ×0.85 bins at run time into `cache/scaled_assets` |
| E environments | five full captures of `humanoid-benchmark/kosmo_assets` (1.85 GB), pinned by `a9/kosmo_placements.json` |
| Training data (not needed to evaluate) | `humanoid-benchmark/a9-pedal-open` at `37ccc5cd`, the stall-trimmed release |

E renders five kosmo_assets environments, 10 cases each (`a9_generalization.E_SCENES`: 10 residential interior,
11 industrial room, 12 office, 20 screening room, 25 building-materials showroom), at the placements in
`a9/kosmo_placements.json`: a visual swap, the bin, the robot and the room's physics stay. That file places the 20 of
the 25 that hold the A9 footprint clear of furniture (its `unplaced`: the four that do not;
`01_EAI_single_room_apartment` is the training room). Download the five full captures at the pinned revision (the
tool compares each SHA-256 with the placement file):

```bash
uv run --no-project --with huggingface-hub==1.31.0 --python python3 \
  evaluation/runners/task_data/a9/tools/generalization/fetch_kosmo.py "$KOSMO"
```

Register the policy to test (`$P`: `<Policy>/<checkpoint>` of `evaluation/policy/<Policy>/deploy.yml`, with its
checkpoint path and Python), then run from the checkout root:

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/evaluation:$PWD/whole_body_controller:$PWD/whole_body_controller/external_dependencies/unitree_sdk2_python"
export HB_SONIC_STARTUP_TIMEOUT_S=600   # a busy machine can miss SONIC's default 120 s start-up deadline
.venv_sim/bin/python -m evaluation.task_suites.run_suite --task A9 --suite all \
  --policy "$P" --input "$KOSMO" --out "$RESULTS/a9" -- --workers 4 --stagger-s 50
```

A rollout takes about 5 GB of GPU memory besides the policy server's 1 GB: `--workers 2` on one 24 GB card. Before
the queue starts, `run_suite` checks the bin's files and the selected kosmo captures (`preflight_assets.py --task A9`),
builds the generated inputs once (floor textures, the scaled bins) and hashes the sources, the bin's files and the
captures into `evaluation_protocol.json`. `--input` is only needed when E cases are selected.

## Reproduce A4

A4 (walk to the drying rack by the window and take the hanging garment down, task `a4`, scene
`sharpa90_laundry_075`) runs as A1 and A9: the same queue, run lists, inference seeds (42–91 ordinary, 92–391
generalization), `seeds.json` and `evaluation_protocol.json`. Its cases are the versioned table
`a4/cases_20261213.json`: 50 ordinary (scene seeds 230000–230049, the training randomization only) and 300
generalization (A 100, B–E 50 each, scene seeds 235000–235299). Its runner is the task's evaluation script
`evaluation/runners/a4_gen_eval.py --case-id`, run as a script by the queue; it checks each case against
`evaluation/runners/a4_generalization.py`, then applies it. The budget is 60 s (the training episodes take 10–14 s). The policy
starts after the reset stood stable for 5 s in the ready posture. Success, judged at every frame: the garment off the
rack and held by the right hand, its lowest point at least 5 cm above the floor, the rack within 10° of upright, the
robot standing. The interface and its checks are in
[the A4 evaluation guide](../runners/task_data/a4/tools/policy_eval/README.md).
See the [A4 case table](a4/cases_20261213.json) for seeds and generalization settings.

Two things to know before comparing numbers:

- **The grip pin is on**, as in `configs/tasks/a4.yaml` and in the training data: once the closed right hand encloses
  the garment, the enclosed cloth particles follow the hand. It is not physical. The runner's `--grip-pin off` runs
  without it (`evaluation/runners/a4_policy_eval.py`); the suite does not pass it.
- **A seed run again can end differently.** GPU physics and SONIC are not bit-reproducible, and the grasp decides the
  episode in a few frames. Compare success rates over the whole seed set, paired by seed, not single rollouts.

Everything the test needs is in this repository and on Hugging Face; the policy under test is yours (any policy
registered in `evaluation/policy/`, [evaluation/README.md](../README.md)):

| What | Where |
| --- | --- |
| Task (its evaluation environment: no scripted expert), runner, suite | this repository (`configs/tasks/a4.yaml`, `src/humanoid_newton/tasks/a4.py`, `src/humanoid_newton/engine/home_soft/garment.py`, `evaluation/runners/a4_*.py`, `evaluation/runners/garment_live_cameras.py`, `evaluation/task_suites/a4/`) |
| Scene `sharpa90_laundry_075`: collision, washer, garment | git files (`assets/scenes/project/sharpa90_laundry_075/`, `assets/articulated/project/sharpa90_laundry_washer_001/`, `assets/objects/project/sharpa90_laundry_garment_001/`) |
| The drying rack and the A distractors | `bash install.sh` (the pinned files of `assets/distribution.json`, delivered with `eai_room_fridge_001`); the rack's one-garment adapter is a git file |
| The room's picture | built once per checkout from `humanoid-benchmark/task-scenes` `scenes_clean/075` (237 MB, pinned revision and SHA-256), see below |
| E environments | five full captures of `humanoid-benchmark/kosmo_assets`, pinned by `a4/kosmo_placements.json` |

Build the room's picture (`assets/bundles/user/sharpa90_laundry_075/background_clean.usdc`, 193 MB, git-ignored;
the tool compares the download and the built file with their recorded SHA-256):

```bash
uv run --no-project --with huggingface-hub==1.31.0 --python python3 \
  evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py --fetch
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py
```

E renders five kosmo_assets environments, 10 cases each (`a4_generalization.E_SCENES`: 10 residential interior,
11 industrial equipment room, 12 open-plan office, 20 tiered screening room, 25 building-materials showroom), at the
placements in `a4/kosmo_placements.json`: a visual swap, the rack, the garment, the robot and the room's physics stay
(`17_075_communal_laundry` is the training room and is excluded). Download the five full captures at the pinned
revision (the tool compares each SHA-256 with the placement file):

```bash
uv run --no-project --with huggingface-hub==1.31.0 --python python3 \
  evaluation/runners/task_data/a4/tools/generalization/fetch_kosmo.py "$KOSMO"
```

Register the policy to test (`$P`: `<Policy>/<checkpoint>` of `evaluation/policy/<Policy>/deploy.yml`, with its
checkpoint path and Python), then run from the checkout root:

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/evaluation:$PWD/whole_body_controller:$PWD/whole_body_controller/external_dependencies/unitree_sdk2_python"
export HB_SONIC_STARTUP_TIMEOUT_S=600   # a busy machine can miss SONIC's default 120 s start-up deadline
.venv_sim/bin/python -m evaluation.task_suites.run_suite --task A4 --suite all \
  --policy "$P" --input "$KOSMO" --out "$RESULTS/a4" -- --workers 4 --stagger-s 50
```

Use `--workers 2` on one 24 GB card. Before the queue starts, `run_suite` checks the scene's files, the room's
picture, the rack and the selected kosmo captures (`preflight_assets.py --task A4`), builds the generated inputs once
(floor textures, C's ×1.15 / ×0.85 garments, into `cache/`: no asset file) and hashes the sources, the scene's files
and the captures into `evaluation_protocol.json`. `--input` is only needed when E cases are selected.

## Reproduce B1

Run from the repository root on a Linux GPU host with the project driver, HF read access and the stock SONIC
binary. B1 runs at 30 Hz with a 60 s policy budget. Ordinary and A-D use the EAI training apartment
(01 in the Kosmo catalog). E replaces the rendered background only. It uses 02, 11, 12, 14 and 20, ten cases
each, with the registered training physics and task objects retained. The pinned captures and their world
transforms come from [the shared placement table](a1/kosmo_placements.json).

```bash
bash install.sh --scene eai_room_fridge_001 --task b1
bash scripts/hb.sh check b1
export PYTHONPATH="src:evaluation:evaluation/runners:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:."
export HB_SIM_PYTHON="$PWD/.venv_sim/bin/python"
PY="$HB_SIM_PYTHON"
KOSMO="$PWD/data/kosmo_assets"
P=ACT/b1v2_b512_s4000
"$PY" evaluation/runners/task_data/b1/tools/generalization/place_scenes.py "$KOSMO" --download --receipt data/eval/b1/kosmo.json
"$PY" -m evaluation.task_suites.preflight_assets --task B1 --suite generalization --input "$KOSMO"
"$PY" -m evaluation.task_suites.b1.checkpoints --policy "$P" --download-root "$PWD/cache/policy_models/hf_b1/act"
```

The ACT download above matches the default registry path. For an existing local copy, omit the download and set
`path` to its `step-004000` folder. Create the ACT server environment with the commands at the top of
[requirements.txt](../baselines/requirements.txt). Set `python` for `b1v2_b512_s4000` in
[ACT/deploy.yml](../policy/ACT/deploy.yml) to the absolute server interpreter path. Keep the simulator in its
own environment. Check that any local overrides in `cache/collection_install/policies.json` agree with these paths.

For GR00T, set `P=GR00T_N17/b1v2_b512_s4000` and repeat the checkpoint download using a separate root.
Set `path`, `python`, `runtime` and `config.hf_hub_cache` in [GR00T_N17/deploy.yml](../policy/GR00T_N17/deploy.yml)
as described in the [B1 policy guide](../../evaluation/runners/task_data/b1/tools/policy_eval/README.md#reference).
The two baseline IDs verify the exact [published checkpoint files](b1/checkpoints.json). Register different
weights under a different ID. The following first checks a local baseline without loading it. The dry run just
prints the queue commands. Real runs also prepare floor textures and scaled objects, hash E captures, record
runtime and policy metadata, and start inference.

```bash
"$PY" -m evaluation.task_suites.b1.checkpoints --policy "$P"
B1=( "$PY" -m evaluation.task_suites.run_suite --task B1 --policy "$P" --input "$KOSMO" )
OUT="$PWD/data/eval/b1/$P"
"${B1[@]}" --out "$OUT/preview" --dry-run
"${B1[@]}" --suite ordinary --out "$OUT/ordinary" -- --workers 1
"${B1[@]}" --suite generalization --out "$OUT/generalization" -- --workers 1
"$PY" evaluation/runners/task_data/b1/tools/policy_eval/summarize.py --dir "$OUT"
# Optional separate E diagnostic, outside the full report
"${B1[@]}" --suite generalization --category E --out "$PWD/data/eval/b1/diagnostics/$P/E" -- --workers 1
```

The summary covers both folders. Keep diagnostic results outside the summary folder.

The [case table](b1/cases_20261213.json) fixes ordinary seeds 200000-200049 and generalization seeds
210000-210299. A case's inference seed is its zero-based position in the full suite plus 42, including in subsets.
The runner checks the case ID, scene seed and variant before policy startup. Compare `runs.txt`, `seeds.json`
and `evaluation_protocol.json` across hosts. The latter is generated on a real run. The separate
[expert replay](../../evaluation/runners/task_data/b1/tools/policy_eval/README.md#expert-replay-at-30-hz-without-a-model)
uses recorded training seeds, with no model and no E substitution.

## Compare results

Compare `evaluation_protocol.json`, `seeds.json`, each episode's
`policy_result.json` and `start.json` where present. Check the Git commit or
source hashes, checkpoint revision, scene inputs, standard SONIC, start pose
and camera profile. `frames.jsonl` and the controller trace capture the actual
rollout. GPU and driver differences can affect numerical results. Report
infrastructure interruptions separately and retry their original cases.

## C6

See [C6 plain and A–D cases](c6/README.md) for the 300-case protocol.

## A2 (native 50 Hz)

The [A2 evaluation](../a2/README.md) runs every scheduled case, whatever the results so far.
Repeated infrastructure errors can pause the collection. The [collection guide](../../docs/a2_evaluation.md)
covers the A2 seed protocols, case selection and success criteria.

## A3/A7 rendering history

The published A3/A7 results were rendered on an RTX 4090 with NVIDIA driver
570.124.04 and OVRTX 0.5.1. Other drivers (595.71.05 seen) render the A3
kitchen's sRGB textures (cabinet fronts, refrigerator) about 25 % darker; the
A3 live cameras author them as raw on any driver other than 570
(`a3/clean_live_cameras.py`, `HB_A3_TEXTURE_SPACE=sRGB|raw` overrides), which
matches the published render. `render_check` still stops a batch whose probe
frames differ from the reference.
