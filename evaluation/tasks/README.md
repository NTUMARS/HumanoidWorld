# Evaluation tasks (one YAML per task)

```
evaluation/tasks/g1/<task>.yaml     G1 + INSPIRE tasks
evaluation/assets/humanoidworld.lock.json   official G1 snapshot, file hashes and per-task inputs
evaluation/assets/g1-models.lock.json       trained model inventory and pinned revisions
evaluation/run.py                   the entry point
```

## G1 quick start

Follow the [two-checkout guide](../G1_PAIR.md), then run these commands from the repository root.
The official base snapshot is sufficient for this diagnostic.

```bash
bash scripts/g1.sh --list
bash scripts/g1.sh --check-network
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json --check
bash scripts/g1.sh --task a12 --policy ACT/a12_step5000 --category plain --n 1 --results results/a12-probe
```

Use `--dry-run` to print commands. A full evaluation needs explicit task policies and a fresh results root.
See [policy selection](../README.md#select-a-policy) and [reporting](../README.md#protocol-and-reporting).
Use the [original source workflow](../README.md#alternative-asset-commands) only for development.

## Task YAML

| key | meaning |
| --- | --- |
| `id`, `robot` | file stem and folder (`g1` / `h2`) |
| `task_config`, `scene` | registered task layout and room (`configs/tasks`, `configs/scenes`) |
| `assets` | inputs for the task and robot runtime. The G1 installer reads the official snapshot lock |
| `runner.kind` | `task_dr` (B17/A5/A29 suites, `evaluation/task_dr/dr_fast.py`), `a10_dr`, `task_suites` (A3/A7/A12), `queue` / `queue_cases` (per-seed runners through `evaluation/eval_queue.py`) |
| `seeds` | first seed of plain / generalization (generalization blocks A, B, C, D, E follow in that order) |
| `budget_s` | Simulated seconds. [Budget restrictions](../README.md#run) depend on the runner. |
| `categories` | Per-group counts. The [G1 schedule](../README.md#protocol-and-reporting) has 350 cases per task except C6, which has 300 and omits E. |
| `reference_policy` | Optional G1 metadata. Select a model with `--policy` or `--policy-map`. |
| `blocked` | Optional exclusions for a development task. The 22 release tasks have no blocked categories. |

See the [G1 model guide](../G1_MODELS.md) for supported checkpoints, model-specific packages and downloads.
Paths in the policy's `deploy.yml` are relative to the repository root.

## First run on a new checkout

SONIC builds TensorRT engines under `whole_body_controller/gear_sonic_deploy/` on the first rollout.
Allow several minutes. The engine lock lets one worker build the cache. Other workers wait for it to
finish. A single worker is enough for the diagnostic above.

The G1 wrapper uses shared host loopback by default. The queue leases a DDS domain and two ports for
each active worker. A [private namespace](../G1_PAIR.md#controller-network) is optional.
Use the wrapper for the documented defaults. See [A12 setup and trial counts](../task_suites/parcel/README.md)
for the G1 parcel suite.

## Maintaining the task list

Keep the task YAML, the [G1 input lock](../assets/humanoidworld.lock.json) and the
[policy map](../g1-asset-smoke.json) in sync. For changes to sensors, actions or checkpoints,
also check the [model interface](../README.md#the-model-interface).
Run `bash scripts/test_g1.sh` after installation to validate the registry, schedules and reporting.
