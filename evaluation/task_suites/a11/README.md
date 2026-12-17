# A11 cabinet to window table

For the public G1 evaluation, follow the [two-checkout installation](../../G1_PAIR.md).
The base snapshot includes this task's inputs and reference ACT weights. Run from the code repository root.
Supply an explicit `--policy Family/checkpoint`. The examples use the published reference.

The G1 wrapper uses shared host loopback by default. The queue reserves a DDS domain and two ports per
active worker. Run `bash scripts/g1.sh --check-network` before launching. For an optional private network
namespace, follow [controller networking](../../G1_PAIR.md#controller-network).

Custom checkpoints may use `model.pt`, `model.safetensors` or an indexed set of safetensors shards.
Use a single format per directory. The [checkpoint digest](../checkpoint_files.py) in the run receipt
must match every rollout. The reference policy also has a fixed published hash.

The shared G1 evaluation queue runs the ACT checkpoint. The simulator, camera interface,
snapshot restore logic and dual-table scoring are in this repository. A source archive works without this
repository's Git history. You do not need a simulator patch, a second benchmark checkout, a controller build,
an H2 environment or the training dataset.

## Standalone installation from original sources

Skip this section when using the G1 base snapshot. For a standalone installation, check the
[host requirements](../../../TESTING.md) first. Authenticate
with Hugging Face through `hf auth login` or set `HF_TOKEN` in the environment. The account needs read access
to the [A11 evaluation data](https://huggingface.co/datasets/humanoid-benchmark/a11-cabinet-to-window-table),
[G1 runtime](https://huggingface.co/datasets/humanoid-benchmark/kosmo_assets),
[base scan](https://huggingface.co/datasets/humanoid-benchmark/task-scenes) and
[ACT weights](https://huggingface.co/humanoid-benchmark/act).

```bash
bash install.sh --task a11
bash install.sh --task a11 --check
```

The first command installs the standard simulator and controller environments, the ACT environment
in `cache/a11-act`, and the pinned assets. The standard simulator installer uses Git to obtain the external
Isaac Lab dependency at a fixed revision. An existing matching checkout can be supplied via
`ISAACLAB_CHECKOUT`. The G1 bundle provides TensorRT and ONNX Runtime. A11 runs on the standard G1 SONIC
executable (`target/release`), as every G1 task.
No local CUDA toolkit or TensorRT headers are used to compile SONIC.

With environments already installed, refresh or verify just the HF assets with
`.venv_sim/bin/python evaluation/run.py --task a11 --policy ACT/a11_grasp --fetch` or `--check`. The check is offline.
[assets.py](assets.py) pins revisions and SHA-256 hashes. It checks the controller, model and archives,
validates the extracted files, and verifies all start snapshots against the published plan.
Keep the archives in `cache/a11` for revalidation. A conflicting local file stops installation.

## Run

The first rollout builds TensorRT engines and caches RTX shaders. Allow extra time on a fresh host.
This wait does not consume the fixed 60-second policy budget. To run ordinary case 7 as a diagnostic
after the two-checkout installation, use the following command.

```bash
bash scripts/g1.sh --task a11 --policy ACT/a11_grasp --category plain --pick 7 \
  --workers 1 --results results/a11-plain-007
```

For all 350 cases, use a fresh result root and omit the case selection.

```bash
bash scripts/g1.sh --task a11 --policy ACT/a11_grasp --gpus 0 --workers 1 --results results/a11-full
```

The [task configuration](../../tasks/g1/a11.yaml) delegates to `run_suite` and `eval_queue`.
Add `--dry-run` to inspect the commands without launching a simulation. Use `--category plain` or
`--category A` through `--category E` for one group. Add `--n 1` for the first case in that group.
For multiple GPUs, use `--gpus 0,1 --workers 2 --server-gpu 0` after warming up the first case.

## Evaluation contract

The [case list](cases.json) fixes the order and three seeds per trial. It has 350 cases. The first 10 plain, A, B, C
and D cases and the first 20 E cases are the 70 published trials, with the native state and observation buffers from
the HF evaluation inputs. SONIC's history comes from the live settle (the standard controller cannot load the archived
one), so these starts are not bit-identical to the published evaluation's.

The other 280 cases are marked `"start": "live"`. They reuse the task configuration and display conditions of the
published case with the same variant. The robot starts after it has stood still for five seconds, the rule used to
record the published starts. [extend_cases.py](../parcel/extend_cases.py) generates these rows and documents the seeds
and layout range. A layout that never settles is an infrastructure error. Check all live starts without a policy with
`.venv_sim/bin/python -m evaluation.task_suites.parcel.check_starts --task A11 --output results/a11-starts`.
The archived identifiers inside geometry paths and layout randomization are retained for exact replay.
Only A11 is registered here. The policy uses 30 Hz actions, 12-frame replanning, 50 Hz SONIC control
and a 60-second simulated budget. The runner rejects missing control periods.

| Category | Cases | Published successes | Change |
| --- | ---: | ---: | --- |
| plain | 50 | 1/10 | Training distribution |
| A | 100 | 0/10 | Lighting, background, distractors and camera effects |
| B | 50 | 0/10 | Held-out layouts within the training range |
| C | 50 | 1/10 | Smaller or larger carton |
| D | 50 | 2/10 | Left or right arm starting pose |
| E | 50 | 0/20 | Five KOSMO rooms, ten trials per room |

A placement must contact only the two permitted window tabletops, with at least 80% footprint coverage
on a contacting top. Both hands must release the carton. Foot drift must stay within 25 mm during the
recorded landing audit, which starts at 90% coverage. Pelvis height must be at least 0.68 m.

The published reference is 4/70, including 3/60 generalization trials. It covers only the 70 published cases, so do not
compare it with a 350-case rate. To repeat that selection, run each category with `--n 10` and E with `--n 20`. The
supplementary and earlier trials are excluded. Compare against `cache/a11/rollouts.csv` and `cache/a11/summary.json`. Those files
are reference data only. Fresh GPU physics, inference and rendering can vary across runs.

For the full run, check `results/a11-full/evaluation_summary.json` for coverage and success rate.
Review `runs.txt`, `seeds.json`, `evaluation_protocol.json`, `summary.json` and
`ACT/a11_grasp/<case>/policy_result.json` under your output directory. Each case also records the two
initial camera images, resolved configuration and conditions. Missing or inconsistent results stop
aggregation. Inspect `logs/` for setup or worker errors.
