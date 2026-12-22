# G1 trained policies

Install the [G1 release and official assets](G1_PAIR.md) first. Use the simulation interpreter for the
commands below. A model is always an explicit choice. The evaluator does not substitute weights.

## Quick check

Run this from the repository root. Each probe verifies the downloaded files, loads the actual checkpoint
in a separate policy process and sends one synthetic observation using the task instruction. This needs
a GPU. The probe checks the response shape, numerical values and execution length. It writes no task score.

~~~bash
.venv_sim/bin/python -B scripts/g1_model.py --list
.venv_sim/bin/python -B scripts/g1_model.py --model act --task b1 --fetch --probe
.venv_sim/bin/python -B scripts/g1_model.py --model flash --task c6 --fetch --probe
.venv_sim/bin/python -B scripts/g1_model.py --model ode --task a10 --fetch --probe
~~~

Use `--check` to verify an installed model without loading it. Remove `--fetch` after installation.
The [model list](assets/g1-models.json) names each model's public repository, folder and files. Downloads follow
the repository's main branch, and existing files are kept; `--check` confirms the files are present. For an offline
model checkout use
`--fetch --from-dir DIR` with the original folder structure at `DIR/humanoid-benchmark/<model>/`.
Psi0 also needs the processor snapshot described below. Allow space for both cached and installed weights.
Only download and load checkpoints from trusted sources.

## From a probe to a scored run

~~~bash
# One brief case with the actual FLASH policy. The output is a diagnostic.
.venv_sim/bin/python -B scripts/g1_model.py --model flash --task c6 --run -- \
  --category plain --n 1 --budget-s 1 --results results/c6-check

# An ordinary A10 case at the standard time limit.
.venv_sim/bin/python -B scripts/g1_model.py --model ode --task a10 --run -- \
  --category plain --n 1 --results results/a10-check

# Score all of B1 with its training checkpoint.
.venv_sim/bin/python -B scripts/g1_model.py --model act --task b1 --run -- --results results/b1-full
bash scripts/g1.sh --summary --results results/b1-full
~~~

The arguments after `--` go to the same [evaluation CLI](README.md). The last command pair evaluates B1
on plain and A through E, then displays its results. Omit `--n`, `--pick`, `--budget-s` and `--task-text`
for scored runs. C6 has plain and A through D. Use a different results directory for each experiment.

## Task coverage

The table lists registered G1 task IDs. It does not imply that a trained checkpoint exists for every combination.
Use `--list` for the exact checkpoint names and folders.

| Selector | Deployment | Task IDs |
| --- | --- | --- |
| [act](https://huggingface.co/humanoid-benchmark/act) | ACT | a1, a5, a8, a20, a29, a30, b1, b5, b7a, b7b |
| [flash](https://huggingface.co/humanoid-benchmark/flash) | FLASH | a3, a7, b6, b8, c6 |
| [ode](https://huggingface.co/humanoid-benchmark/ode) | ODEMLP | a3, a7, a9, a10, a20, a29, b1, b5, b6, b7b, b8 |
| [groot](policy/GR00T_N17/README.md) | GR00T_N17 | a3, a4, a7, a9, a10, a12, a20, a29, b1, b5, b6, b7a, b7b, b8, b17, c6 |
| [psi0](policy/PSI0/README.md) | PSI0 | a3, a4, a7, a9, a10, a12, a20, a29, b1, b5, b6, b7a, b7b, b8, b17, c6 |
| [fastwam](policy/FastWAM/README.md) | FastWAM | a3, a7, a9, a10, a12, a20, a29, b1, b5, b6, b7a, b7b, b8, c6 |

The official asset snapshot already provides `ACT/a2_reference50`, `ACT/a11_grasp` and `ACT/a12_step5000`.
Select them directly with `bash scripts/g1.sh --task TASK --policy FAMILY/NAME`.
The A1, A5, A8, A29 and A30 reference policies are the ACT entries above (`--model act --task a1` and so on).
B17, A4 and A9 have no published reference policy.

ACT, FLASH and ODE use the standard policy environment. GR00T, Psi0 and FastWAM each need one additional setup step.
These download model-specific dependencies into the checkout. GR00T requires authorized access to NVIDIA
Cosmos-Reason2-2B. Psi0 uses the corresponding tokenizer and processor. FastWAM uses the Wan2.2 VAE. See the linked deployment guides
for the supported environments and version differences. Choose only the family you need.

~~~bash
bash scripts/install_groot.sh
.venv_sim/bin/python -B scripts/g1_model.py --model groot --task a3 --fetch --probe

bash scripts/install_psi0.sh
.venv_sim/bin/python -B scripts/g1_model.py --model psi0 --task a3 --fetch --probe

bash scripts/install_fastwam.sh
.venv_sim/bin/python -B scripts/g1_model.py --model fastwam --task a3 --fetch --probe
~~~

## Inputs for the released checkpoints

**ODE.** Pass measured hand positions in their physical range of `[0, 1]`. The released checkpoints
use fixed bounds for the 12 hand values at zero-based state indices 29–40 and action indices 64–75.
Rescaling an idle hand by its observed minimum and maximum can amplify sensor noise.

**FastWAM.** Send the original head and chest RGB frames. The [adapter](policy/FastWAM/README.md)
places the head view on the left and the chest view on the right, resizes the pair while preserving
its aspect ratio and center-crops it to the training resolution. Cropping before inference would
apply the transform twice.

## Evaluate a participant policy

Follow the [policy interface](README.md) to implement an adapter in `evaluation/policy/<Family>/`.
G1 accepts two RGB views, 44 state values and action history, then consumes a 64-value SONIC motion token
and 12 hand values per action row. Respect the requested task's timing and history contract. A2 uses 50 Hz.
A11 and A12 bind their rollout receipts to a weight digest, including every shard of split safetensors.

For all 22 tasks provide one entry per task in a JSON map. Use the keys of
[g1-asset-smoke.json](g1-asset-smoke.json), replace the diagnostic policies with the policies under test,
and verify the mapping before scoring.

~~~bash
bash scripts/g1.sh --all --policy-map my-g1-policies.json --check
bash scripts/g1.sh --all --policy-map my-g1-policies.json --results results/my-g1-run
~~~

The evaluator prints success rates and writes `evaluation_summary.json`. Check `complete`, planned and
completed counts before comparing scores. The pooled rate weights each completed episode equally.
A crashed worker, a missing file or an unfinished episode cannot count as a successful or failed task.
