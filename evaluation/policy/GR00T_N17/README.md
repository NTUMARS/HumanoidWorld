# GR00T N1.7 for the G1 evaluation

Use a full model from [humanoid-benchmark/groot](https://huggingface.co/humanoid-benchmark/groot/tree/4a716e4d15cd3f3c59311ba4d8dcef56a4ce8cd3).
The registered task folders and file hashes are in [the model lock](../../assets/g1-models.lock.json).
[deploy.yml](deploy.yml) selects each task's prompt, training step and local model directory.
A model registration records compatibility checks and provenance. Measure rollout performance separately.

## Install once

1. Complete the [G1 installation](../../G1_PAIR.md) on Linux x86-64. Use a CUDA-capable driver compatible with
   the G1 runtime and the GR00T environment, a BF16-capable GPU and FFmpeg 4 to 7.
2. Request access to [NVIDIA Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).
   Set `HF_TOKEN` in the calling shell using your secret manager, or point `HF_TOKEN_PATH` to the token file
   for an approved account. Keep credentials outside the repository. Install from the repository root.

```bash
bash scripts/install_groot.sh
bash scripts/install_groot.sh --check
```

The default installer fetches [Isaac-GR00T at the training revision](https://github.com/NVIDIA/Isaac-GR00T/tree/7aa0bca50f1097f8b17f5c274c98264b72a1419f)
under `upstream/Isaac-GR00T` using Git. It uses the upstream
[uv lock](https://github.com/NVIDIA/Isaac-GR00T/blob/7aa0bca50f1097f8b17f5c274c98264b72a1419f/uv.lock)
and creates `.venvs/groot` with Python 3.12, PyTorch 2.9.0, Transformers 4.57.3 and FlashAttention 2.8.3.
It downloads the gated [Cosmos revision](https://huggingface.co/nvidia/Cosmos-Reason2-2B/tree/9ce19a195e423419c349abfc86fd07178b230561)
under `cache/huggingface/hub` and verifies the weight digest. Budget about 4.88 GB for the Cosmos weights,
plus the inference environment, task weights and temporary copies. The base G1 asset checkout does not contain
these optional model dependencies. The first installation needs access to the upstream packages, GitHub and HF.

For a compatible existing installation, export `HB_ENV_GROOT` as the absolute path of its Python executable
**before both setup and evaluation**. The installer then skips Git and uv. Install the pinned `gr00t` package
in that interpreter or provide its source at the runtime path in `deploy.yml`. The checkout takes precedence
over a package in the interpreter. Paths in the deployment file are relative to the code root.

`--check` inspects the interpreter, Python dependencies and Cosmos snapshot without downloading files.
`--offline` permits building from the local runtime checkout and populated uv cache. Both modes need a complete
local Cosmos snapshot. Neither runs a policy.

## Choose a task

List the supported tasks and fetch just one checkpoint with the G1 simulator's Python.
For a local mirror, append `--from-dir DIR` to the fetch command with files under
`DIR/humanoid-benchmark/groot/<folder>` as in the model lock.

```bash
.venv_sim/bin/python -B scripts/g1_model.py --model groot --list
.venv_sim/bin/python -B scripts/g1_model.py --model groot --task c6 --fetch
.venv_sim/bin/python -B scripts/g1_model.py --model groot --task c6 --check
bash scripts/g1.sh --task c6 --policy GR00T_N17/c6_b512_s8000 --category plain --n 1 --dry-run
```

After verifying the dry run, use a short diagnostic to check model loading and the first decisions.
The duration applies to simulation time. The first launch may spend much longer initializing CUDA and SONIC.

```bash
bash scripts/g1.sh --task c6 --policy GR00T_N17/c6_b512_s8000 \
  --category plain --n 1 --budget-s 1 --results results/groot-c6-probe
```

For a single plain A3 episode, combine download and evaluation in one command.

```bash
.venv_sim/bin/python -B scripts/g1_model.py --model groot --task a3 --fetch --run -- \
  --category plain --n 1 --results results/groot-check
```

Use fresh result directories for full evaluations. Follow the [reporting instructions](../../G1_PAIR.md)
and record the model revision and task ID. The full C6 suite uses plain plus A to D.
The wrapper uses shared host loopback by default, including for A12 and B5.
Run `bash scripts/g1.sh --check-network` to verify the current setup.
See [controller networking](../../G1_PAIR.md#controller-network) for optional isolation.

## Supported deployments

| G1 task ID | Explicit `--policy` value | HF folder |
|---|---|---|
| `a3` | `GR00T_N17/a3_v4_trim3f_s4000` | `a3-fridge-open-v4/b512-trim3f/step-004000` |
| `a4` | `GR00T_N17/a4_cmd_s15000` | `a4-garment-off-rack-expert-v1/b512-cmd/step-015000` |
| `a7` | `GR00T_N17/a7_v4_trim3f_s4000` | `a7-cabinet-close-v4/b512-trim3f/step-004000` |
| `a9` | `GR00T_N17/a9_b512_s4000` | `a9-pedal-open/b512/step-004000` |
| `a10` | `GR00T_N17/a10v3_b512_s4000` | `a10-trolley-push-v3/b512/step-004000` |
| `a12` | `GR00T_N17/a12_cmd_s13000` | `a12-parcel-through-bedroom-door/b512-cmd/step-013000` |
| `a20` | `GR00T_N17/a20_trimv2_s4000` | `a20-basket-transfer/b512-trimv2-pure/step-004000` |
| `a29` | `GR00T_N17/a29_b512_s4000` | `a29-drawer-close/b512/step-004000` |
| `b1` | `GR00T_N17/b1v2_b512_s4000` | `b1-riceball-microwave/b512-v2/step-004000` |
| `b5` | `GR00T_N17/b5_b512_s4000` | `b5-chair-push-standing-start/b512/step-004000` |
| `b6` | `GR00T_N17/b6v6pure_s4000` | `b6-pedal-bin/b512-v6-pure/step-004000` |
| `b7a` | `GR00T_N17/b7black_leaddrop_s4000` | `b7-black-clothes-hamper/b512-leaddrop/step-004000` |
| `b7b` | `GR00T_N17/b7green_leaddrop_s4000` | `b7-green-clothes-hamper/b512-leaddrop/step-004000` |
| `b8` | `GR00T_N17/b8_b512_s4000` | `b8-table-wipe/b512/step-004000` |
| `b17` | `GR00T_N17/b17_cmd_s51000` | `b17-tray-carry-bar-expert-v2/b512-cmd/step-051000` |
| `c6` | `GR00T_N17/c6_b512_s8000` | `c6-bathroom-door-fetch/b512/step-008000` |

The A1 ground-pickup release is a different task from A1 bread placement. The A28 release has a
different task ID and training contract from A11. Neither is selected. The A29 release uses black-marble
30 Hz training data. Some training revisions differ from those of the bundled reference policies.
Use each checkpoint's own `protocol.json` when documenting a comparison.

## Observation and action contract

- The current `ego_view` and `chest` images are separate RGB uint8 arrays. The adapter uses the
  checkpoint's evaluation resize and centre crop, the formalized task text and the Qwen3-VL chat template.
- State has 44 values in benchmark order, with 29 body joints, 6 measured values per hand and 3 projected
  gravity values. Checkpoint statistics provide the normalization.
- The processor decodes the first 16 trained rows of the 40-row model horizon. Each row consists of
  64 SONIC values, 6 left-hand values and 6 right-hand values. A4, A12 and B17 use commanded hand
  targets. Other selected models use the measured hand convention. The policy server pads short chunks
  only after validating the adapter output. No action history or earlier video frames are required.
- H2, joint47, hybrid 78-column controllers and head-only AURA packages are outside this adapter's scope.
  The task text, model folder identity, training step, cameras, modality order, normalization dimensions,
  checkpoint shapes and finite action values are checked before or during inference.
