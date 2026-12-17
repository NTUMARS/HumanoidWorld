# Policy evaluation

The default suite is G1. Use `python evaluation/run.py --robot h2 --list` to see the optional H2 tasks. Pass `--robot h2` explicitly for H2 runs. The optional A17 and A18 visual distractor sets now contain three objects. The A14 bulb task is excluded.

The simulator owns task state, physics, rendering and scoring. A separate policy server consumes observations and
returns actions. Use the same evaluation entry point for the shipped adapters and your own models.

## Install and check

Run these commands from the repository root after following the [two-checkout guide](G1_PAIR.md)
and [host checklist](../TESTING.md). Place the official asset checkout in `../hw-data` (the snapshot is its `assets/` folder).

```bash
bash scripts/g1.sh --bundle ../hw-data/assets
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json --check
bash scripts/g1.sh --list
bash scripts/g1.sh --check-network
```

The [base lock](assets/humanoidworld.lock.json) pins 4,505 files at
[ntumars/HumanoidWorld revision af6a8b9f](https://huggingface.co/datasets/ntumars/HumanoidWorld/tree/af6a8b9f0f5f297ab3a52b12c43d9bff772e2481/assets).
Setup can fetch the pinned Isaac Lab commit, Python dependencies and NVIDIA OVRTX over the network.
The host must provide Vulkan, OpenGL, libXft and libXss. For a disconnected setup use
[the supplemental snapshot and complete wheelhouse](G1_PAIR.md#optional-extras).

The wrapper configures the simulation and policy interpreters and runs `evaluation/run.py --robot g1 --offline`.
All G1 tasks, including A11, A12 and B5, use shared host loopback by default (`HB_ROLLOUT_WRAPPER=env`).
The queue assigns each active worker a DDS domain and two controller ports. `--check-network` tests this
setup before a rollout. See [controller network](G1_PAIR.md#controller-network) to opt into a private
network namespace for queued rollouts.

## Select a policy

G1 requires an explicit model for each selected task, including when printing a dry run. A task YAML's
`reference_policy` describes a reference but never selects it. Use **one** of these options.

- `--policy Family/checkpoint` selects the same model for the requested tasks. A10 also accepts `--policy ode`
  with the corresponding ODE-MLP checkpoint installed.
- `--policy-map FILE` reads a JSON object keyed by full task ID. Every selected task must be present. For
  example, `{"a11":"ACT/a11_grasp","a12":"ACT/a12_step5000"}` selects two task models from the base snapshot.

Two maps are available for diagnostics.

| Map | Required files | Task models | Interface probes |
| --- | --- | --- | --- |
| [Base](g1-asset-smoke.json) | Official base snapshot | A2, A11 and A12 | `ACT/asset_probe` reuses A12 on 19 tasks |
| [Supplemental](g1-smoke-policies.json) | Additional weights in the [supplement](assets/g1-pair-extras.lock.json) | 14 tasks | `ACT/interface_check` reuses B1 on A1, A4, A5, A8, A9, A29, A30 and B17 |

Both aliases disable the checkpoint's instruction check. Use `--n` or `--pick` to limit diagnostic rollouts.
These probes verify the interface only. To report a benchmark score, create your own map of
[compatible task policies](G1_MODELS.md) without either alias.

## Run

```bash
# One ordinary B6 diagnostic with the base map.
bash scripts/g1.sh --task b6 --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --results results/b6-check

# One ordinary case per task for a pipeline check.
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --results results/plain-check

# Score all 350 B6 cases with an ODE-MLP policy trained on B6.
.venv_sim/bin/python -B scripts/g1_model.py --model ode --task b6 --fetch
bash scripts/g1.sh --task b6 --policy ODEMLP/b6v6p_s5000 --results results/b6-full
bash scripts/g1.sh --summary --results results/b6-full
```

- Start with one worker. SONIC builds its TensorRT engines on first use. Use `--gpus 0,1 --server-gpu 0 --workers 2`
  when the host has enough GPU memory. Isolate resource-intensive tasks if startup or rendering times out.
- Repeat `--task` or `--category` to select several entries. Without `--category` the runner selects every
  available category. `--n` sets a count **per category**. `--pick` accepts unique one-based positions in a
  category and overrides `--n`. A10 plain uses seeded runs and requires `--n` for a short selection.
- `--budget-s` sets simulated policy seconds for diagnostics. A10, A20 and B5 reject overrides. A11 and A12
  require their protocol values of 60 and 30 seconds, respectively. Omit this flag for all five and for full
  evaluations. Other fixed suites require whole seconds except A2, which accepts at least one 50 Hz frame.
  A8, B6, B7 and B8 accept at least one 30 Hz frame. Unsupported selections fail before any task launches.
- `--dry-run` prints the planned commands. Some runners use the simulation interpreter to enumerate cases.
  `HB_PREVIEW_FIRST_FRAME=1` requests the first pair of camera images where supported. Previews have no score.
- `--results DIR` sets the results root. Prefer a fresh directory per experiment. The default is `results/`.
  Queue and fixed-suite outputs live under `eval/<task>/<Family__checkpoint>/<category>/`. A5, A10, A29 and
  B17 use `work/<task>/` unless `HB_DR_OUT` overrides it. `--out` overrides the per-run output layout.
- Repeat a selection after fixing an infrastructure problem. Completed episodes can be reused. The queue keeps
  failed attempts separate from scored results and exits nonzero on a worker or server failure.

## Protocol and reporting

| Task | plain | A | B | C | D | E | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Each task except C6 | 50 | 100 | 50 | 50 | 50 | 50 | 350 |
| C6 | 50 | 100 | 50 | 50 | 50 | — | 300 |

All 22 G1 tasks together plan 7,650 episodes. The plain group uses training-time randomization. Categories A–E
vary visual appearance, spatial layout, object geometry, initial robot state and room respectively. Task
failures never end an evaluation early. In A2, repeated infrastructure errors pause the collection.

**Success rate** equals successes divided by completed cases. **Coverage** equals completed cases divided by
planned cases. Report both by task and category. A run with no completed cases has no success rate.
Infrastructure errors, unfinished runs and missing records do not count as policy failures. A10 uses the
[`a10_relaxed_v1` reporting rule](a10_dr/score.py).

A scored command writes `evaluation_summary.json` under its results root. `--n`, `--pick` and overrides to the
task text or budget produce `diagnostic_summary.json`. With `--results DIR`, budget and task-text overrides
use `DIR/diagnostics/<id>/`. Check `status`, `complete`, `overall`, `categories`, `cases` and `errors`.
A complete selection may cover just one category. Compare planned counts to the protocol before calling a
result complete for the entire benchmark. `--summary` scans saved rollouts in the specified root, while the
automatic JSON report covers the current command. A nonzero return code indicates a failed check, runner error
or incomplete selection.

## Alternative asset commands

The direct entry point supports machines with a working simulation environment and access to the required asset
and model repositories. On this path, `--fetch` downloads and verifies release files and any explicitly selected
locked checkpoint. `--check` verifies without downloading. `--prepare` also prepares task inputs for all categories
and stops before rollouts. These operations can run without a policy to process task assets only.

```bash
.venv_sim/bin/python evaluation/run.py --task b6 --policy FLASH/b6v6_b512_s14000 --fetch
.venv_sim/bin/python evaluation/run.py --task b6 --policy FLASH/b6v6_b512_s14000 --check
.venv_sim/bin/python evaluation/run.py --task b6 --policy FLASH/b6v6_b512_s14000 --prepare
```

Add `--from-sources` for the original asset groups. For a legacy prebuilt snapshot, combine it with `--offline`.
By default `--offline` verifies the pinned release archives and task files, checks prebuilt inputs locally and
verifies selected model groups separately. It never falls back to online downloads. Use the wrapper for the paired
installation so the controller, cache paths and policy environments match. See [asset coverage](assets/MISSING.md).

## Layout

| Path | Purpose |
| --- | --- |
| `run.py`, `hb_eval/` | Selection, verification and reports |
| `tasks/{g1,h2}/*.yaml` | Task specifications and [format](tasks/README.md) |
| `assets/` | Release, supplement, source and checkpoint locks |
| `policy/<Family>/` | Adapter and checkpoint registry |
| `serve_policy.py`, `policy_client.py`, `policy_wire.py` | Server, client and message format |
| `eval_queue.py` | Per-seed rollouts sharing one policy server |
| `runners/`, `task_dr/`, `a10_dr/`, `task_suites/` | Task implementations and scoring |
| `b17_tray/`, `a29_drawer/`, `a5_box_trolley/` | Jobs and condition sets |
| `baselines/`, `augmentation/` | Baseline runtime and training code |

See also [A11](task_suites/a11/README.md), [A12](task_suites/parcel/README.md), [A2](../docs/a2_evaluation.md),
[A4](runners/task_data/a4/tools/policy_eval/README.md), [A9](runners/task_data/a9/tools/policy_eval/README.md)
and the [fixed suites](task_suites/README.md) for implementation details.

## Train or register your own policy

Expert training datasets are separate from the evaluation bundle. The task YAML's `train` section describes the
dataset, episode range, contract and baseline recipe. Automatic fetching requires a pinned dataset revision and
read access. For example, the following commands train an ACT model on B6.

```bash
.venvs/baselines/bin/python evaluation/train.py --task b6 --fetch-only
.venvs/baselines/bin/python evaluation/train.py --task b6 --policy act --name my_act --gpu 0
bash scripts/g1.sh --task b6 --policy ACT/my_act --category plain --n 1 --results results/my-act
```

For a custom model, create an adapter and place your checkpoint in the corresponding directory.

```bash
bash scripts/new_policy.sh MyPolicy --env baselines
# Implement evaluation/policy/MyPolicy/model.py and put weights in checkpoints/MyPolicy/demo/.
bash scripts/g1.sh --task b6 --policy MyPolicy/demo --category plain --n 1 --results results/my-policy
```

Use `--python` with an interpreter path in place of `--env baselines` for a separate policy environment.
`evaluation/train.py --help` describes training options. Arguments after `--` go to `evaluation/baselines/train.py`.
The large models (GR00T N1.7, Psi-Zero, FastWAM), and the small ones with the action error measured during training,
are trained with `training/train.py` ([training/README.md](../training/README.md)).

### Training data

> **The datasets are provided as recorded. Pre-processing, including normalization, is left to the user.** In many tasks
> the expert uses one hand only. The measured joints of the other hand vary within a range of about 0.0001 to 0.001 and
> its command is constant. Normalization by min / max or quantiles should take this into account. The affected tasks, a
> check script and the recommended handling are in
> [Idle hands and normalization](../training/README.md#idle-hands-and-normalization).

The scripted expert records LeRobot v2.1 datasets. These usually include `meta/info.json`, `meta/episodes.jsonl`,
`meta/tasks.jsonl`, `data/chunk-*/episode_*.parquet` and `videos/chunk-*/<camera>/episode_*.mp4`.
The data contract in `evaluation/baselines/data.py` maps columns to model inputs and outputs.

| Contract | State | Action rows | Cameras |
| --- | --- | --- | --- |
| `g1_sonic_cmd` | 44 values from `observation.state[0:29]`, `observation.inspire_left_hand_state` 6, `observation.inspire_right_hand_state` 6, `observation.projected_gravity` 3 | 76 values from `action.motion_token` 64, `teleop.inspire_left_hand_cmd` 6, `teleop.inspire_right_hand_cmd` 6 (the commanded DFX6) | `observation.images.ego_view`, `observation.images.chest` |
| `g1_sonic_dfx6` | Same 44 inputs | 76 values from `action.motion_token` 64 + the measured DFX6 of the same row | as above |
| `h2_sharpa` | 78 values from `observation.state` 75 + `observation.projected_gravity` 3 | 75 values from `action.body_target` 31, `action.hands` 44 | `head`, `chest` |

A2 uses the `g1_sonic_cmd` contract at 50 Hz with 16-row chunks. Its preflight checks the model's
`config.json`. A11 and A12 use the standard 30 Hz SONIC path and require `model.pt` or safetensors for their checkpoint
receipts. A live settle supplies the SONIC history, so episode starts can differ from older archived starts.

## The model interface

```python
class Model:
    video_frames = 0    # optional: > 0 also sends the last N head and chest frames (30 Hz)
    history_length = 1  # optional: 2 also sends the head and chest frames 15 frames before t

    def __init__(self, cfg): ...     # cfg = deploy.yml + the checkpoint's entries + checkpoint_name, checkpoint_path,
                                     # task (instruction), device ("cuda:0"), work_dir (run directory)
    def reset(self): ...             # optional: a rollout starts (clear per-episode state)
    def get_action(self, obs): ...   # -> (T, 76) array, 1 <= T <= 40, physical units, or a dict with
                                     #    "action" and optional "execution_steps", "sampling_steps", "router"
```

A family needs a `model.py` adapter and a `deploy.yml` registry. Set `env` to a policy environment or `python` to
the interpreter path. Put weights under `checkpoints/<Family>/<name>/` for automatic discovery or register a path
in `checkpoints` in the YAML. A registered `default_checkpoint` does not remove the explicit policy requirement.
Use `action_space: sonic_dfx6` for custom public G1 policies. The client also supports other layouts for specialized
runners. The server runs under `python -I -B` with Hugging Face offline. If provided, `self.info` is copied into
the results.

### Observations

The `obs` dictionary holds NumPy arrays at policy frame `t`, normally sampled at 30 Hz.

| Key | Shape, type | Content |
| --- | --- | --- |
| `frame`, `history_frame`, `seed` | int | policy frame, the frame of `history_images`, sampling seed (`seed*100000 + frame`) |
| `images` | `{"ego_view", "chest"}`: 480x640x3 uint8 | head and chest D455 colour at `t`, rendered live |
| `history_images` | same | the frames at `t-15` |
| `video` | `{"ego_view", "chest"}`: Nx480x640x3 uint8 | with `video_frames = N`, frames `t-N+1 .. t` |
| `state` | (44,) float32 | body joints 29 (rad), measured left DFX6, measured right DFX6, projected gravity 3 (pelvis frame) |
| `past_actions` | (40, 76 or 78) float32 | executed rows before `t`, oldest first (row 39 is frame `t-1`) |
| `history_valid` | (40,) float32 | 1 where a `past_actions` row exists |

DFX6 is the INSPIRE hand's normalized opening in hardware order (pinky, ring, middle, index, thumb bend, thumb
rotation). A value of 1 means open and 0 means closed.

### Actions

On the standard path the client executes row 0 at frame `t` and row `k` at `t+k`. It queries again after 12 rows or after
`execution_steps` rows when fewer. Inference takes no simulated time.

| Action space | Columns | Execution |
| --- | --- | --- |
| `sonic_dfx6` | 0-63 SONIC motion token, 64-69 left DFX6, 70-75 right DFX6 | SONIC receives a token every 20 ms. Hand row `k` is the PD target for frame `t+1+k`. A polynomial reply (FLASH, `execution: control_rate`) is evaluated at every 20 ms period |
| `sonic_hand7` | 0-63 token, 64-70 left 7D virtual hand, 71-77 right | The virtual hand goes through `G1ToInspireHandConverter` to a DFX6 command |

## Baselines and parallel evaluation

`baselines/` includes ACT, DP, FM-DiT, FLASH, ODE-MLP and ODE-DiT networks, training, checkpoint loading and
adapters. The baseline environment is `.venvs/baselines`, with pins in `policy/envs/baselines.txt`.

`eval_queue.py` runs up to `--workers` episodes against one loaded policy server. Each episode starts its own
scene, controller and renderer. Each request has its own sampling seed. Rendering settings remain fixed.
The queue uses a separate work directory and socket for each invocation. Use `bench_policy.py` to measure
per-request latency and see `inference_speedups.py` for model optimizations.
