# A12 — Carry a parcel through the bedroom door

For the public G1 evaluation, follow the [two-checkout installation](../../G1_PAIR.md).
The base snapshot includes this task's inputs and reference ACT weights. Run from the code repository root.
Supply an explicit `--policy Family/checkpoint`. The examples use the published reference.

The G1 wrapper uses shared host loopback by default. The queue reserves a DDS domain and two ports per
active worker. Run `bash scripts/g1.sh --check-network` before launching. For an optional private network
namespace, follow [controller networking](../../G1_PAIR.md#controller-network).

Custom checkpoints may use `model.pt`, `model.safetensors` or an indexed set of safetensors shards.
Use a single format per directory. The [checkpoint digest](../checkpoint_files.py) in the run receipt
must match every rollout. The reference policy also has a fixed published hash.

## Standalone installation from original sources

Skip this section when using the G1 base snapshot. For a standalone installation, check the
[host requirements](../../../TESTING.md) first.
Sign in to Hugging Face with read access to the team's assets, task scenes,
A12 inputs and model. The installer also accepts an externally set `HF_TOKEN`.

```bash
bash install.sh --task a12
export HB_PYTHON="$PWD/.venv_sim/bin/python"
uv venv --python "$HB_PYTHON" cache/a12-act
uv pip install --python cache/a12-act/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  -r evaluation/task_suites/parcel/requirements.txt
"$HB_PYTHON" evaluation/run.py --task a12 --policy ACT/a12_step5000 --fetch
"$HB_PYTHON" evaluation/run.py --task a12 --policy ACT/a12_step5000 --check
```

For standalone runs using the environment above, export
`HB_ENV_BASELINES="$PWD/cache/a12-act/bin/python"`. The standard G1 wrapper selects
`.venvs/baselines/bin/python` automatically. The fetch step verifies
SHA-256 digests for the G1 runtime, controller, model, 100 recorded starting states,
room 081, boxes and five pairs of visual and collision scan archives. It also
builds and verifies the five transformed rooms. The check step works offline.

- [G1 and rooms](https://huggingface.co/datasets/humanoid-benchmark/kosmo_assets/tree/3a07308fd4634c9c2a0dfe3f9abeefb9d451983e)
  are registered in `evaluation/assets/kosmo_assets.lock.json`.
- [A12 starts](https://huggingface.co/datasets/humanoid-benchmark/a12-parcel-through-bedroom-door/tree/764beca50b375fa00c1cfde43a31ab6760618a8a/evaluation),
  [room 081](https://huggingface.co/datasets/humanoid-benchmark/task-scenes/tree/0d0cd9906d3f5280b9147da6006f0ffedbe711cf/scenes/081)
  and [ACT step 5000](https://huggingface.co/humanoid-benchmark/act/tree/1704ddef0d826617ba958d7408a6580be1b06911/a12-parcel-through-bedroom-door/b64/step-005000)
  are pinned in `assets.py`.

## Run

After the two-checkout installation, use the first command for a one-case diagnostic
and the second for the full 350-case evaluation. Both use the fixed 30-second policy budget.

```bash
bash scripts/g1.sh --task a12 --policy ACT/a12_step5000 --category plain --n 1 --results results/a12-check
bash scripts/g1.sh --task a12 --policy ACT/a12_step5000 --results results/a12-full
```

The first launch creates device-specific TensorRT engines and renderer caches.
Allow several minutes before the first action. Use a fresh installation for a
different GPU architecture. For multiple identical GPUs, add
`--gpus 0,1 --workers 2 --server-gpu 0`. Select a single group with
`--category E` or another category from the table.

| Category | Trials | Variation |
| --- | ---: | --- |
| plain | 50 | Reference room |
| A | 100 | Appearance and cameras |
| B | 50 | Held-out starting layouts |
| C | 50 | Carton dimensions |
| D | 50 | Arm posture |
| E | 50 | Five residential scenes with ten starts each |

## Historical 70-trial selection

This historical subset uses the standalone interpreter above. The public suite has 350 trials.
Run the first 10 plain and A–D trials each, followed by 20 E trials. The E subset uses
the first four matched layout seeds in each of the five rooms. The case IDs,
controller state, inference seeds and scoring stay fixed.

```bash
"$HB_PYTHON" evaluation/run.py --task a12 --policy ACT/a12_step5000 --category plain --category A --category B --category C --category D --n 10 --out results/a12-70
"$HB_PYTHON" evaluation/run.py --task a12 --policy ACT/a12_step5000 --category E --n 20 --out results/a12-70/E
```

## Protocol

Each case uses a fixed scene, layout and inference seed. The first 10 plain
and A–D cases and all E cases have a recorded start. A12 restores its
physical snapshot, hand actuators and observation buffers. It runs on the
standard G1 SONIC controller (`target/release`), as every G1 task; that
controller cannot load the archived decoder history, so its history comes from
the live settle before the snapshot is restored (`start.sonic_history =
live_settle`). Starts are therefore not bit-identical to the published A12
evaluation, which restored that history with a separate controller build.

The other 250 cases are marked `"start": "live"`. The robot starts with the
parcel in its hands once it has stood still for 0.2 s within the limits in
[live_start.py](live_start.py). [extend_cases.py](extend_cases.py) generates
these rows. A layout that never settles is an infrastructure error. Check all
live starts without a policy with
`.venv_sim/bin/python -m evaluation.task_suites.parcel.check_starts --task A12 --output results/a12-starts`.

The policy runs at 30 Hz with a 30 s simulation budget. The robot and parcel
must fully clear the doorway while the robot stands, retains the carry posture
and keeps the parcel within 5 cm of its initial wrist-relative offset.
Every 5 ms, the evaluator sums absolute normal forces on the robot and parcel
from static scene contacts, excluding foot support near the ground. The first
sum above 100 N fails the case.

The full wrapper command writes `results/a12-full/evaluation_summary.json` and stores case results in
`results/a12-full/eval/a12/ACT__a12_step5000/<category>/`.
`seeds.json` and `evaluation_protocol.json` provide reproducibility records.
Each case has a `policy_result.json`. The evaluator recomputes the predicates
before writing `summary.json` and rejects missing or invalid results.
Use a new output directory for each independent run.
