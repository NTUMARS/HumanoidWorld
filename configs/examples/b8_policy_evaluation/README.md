# B8 plain evaluation inputs

[`plain50_inputs/`](plain50_inputs/) freezes the task configuration and
coffee-stain effects for public seeds 101–150. Use this same snapshot for
the ODE and FLASH evaluations. The historical policy budget is 60 simulated
seconds per seed.

The original 20 seeds use `data/eval/b8_g4_20/inputs/`. Seeds 121–150
use `data/eval/e50_1116/b8_inputs/inputs/`. All 100 files match the
hashes in the original release plans, the consolidated
`data/eval/e50_1116/manifest.json`, and the archived GR00T and Psi0
policy results. The consolidated manifest SHA-256 is
`37cbc7e44d11f4a6ae18706d8789a558f944cbc41d3d65940114d32ac44e4f6e`.

Verify the copied inputs from this repository root.

```bash
inputs="$PWD/configs/examples/b8_policy_evaluation/plain50_inputs"
(cd "$inputs" && sha256sum -c SHA256SUMS)
```

Follow [G1 setup](../../../evaluation/G1_PAIR.md) from the code root. Select a registered
[trained model](../../../evaluation/G1_MODELS.md) for the [B8 runner](../../../evaluation/runners/b8_policy_eval.py).
For example, fetch the B8 FLASH checkpoint and run the first plain case with its standard time limit.

```bash
.venv_sim/bin/python -B scripts/g1_model.py --model flash --task b8 --fetch --check
bash scripts/g1.sh --task b8 --policy FLASH/b8_b512_s12000 \
  --category plain --n 1 --results results/b8-flash-check
```

For generalization, see [the A–E plan](../b8_generalization_plan.json) and
[the public task configuration](../../../evaluation/tasks/g1/b8.yaml).
