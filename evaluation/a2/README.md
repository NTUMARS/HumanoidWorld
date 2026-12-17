# A2 evaluation

Follow the [two-checkout guide](../G1_PAIR.md) from the repository root.
The base snapshot contains the reference ACT weights and task inputs. The first command below
runs one ordinary case. The second schedules the 350-case suite.

```bash
bash scripts/g1.sh --task a2 --policy ACT/a2_reference50 --category plain --n 1 --results results/a2-probe
bash scripts/g1.sh --task a2 --policy ACT/a2_reference50 --results results/a2-full
```

All scheduled cases run, whatever the results so far. Repeated infrastructure errors can pause the run. Check `evaluation_summary.json` for status and coverage.

## Standalone collection protocol

The standalone entry is `evaluation.task_suites.run_suite`. See [A2 evaluation and reproduction](../../docs/a2_evaluation.md)
for the case list, checker and historical protocol.

A2 defaults to the `unique350_v2` protocol. Use `--task-protocol e10_v1`
with the standalone entry to reproduce published ten-scene E10 results.
