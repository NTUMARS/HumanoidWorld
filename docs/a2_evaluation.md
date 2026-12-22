# A2 evaluation and reproduction

Place the cup upright on the tray and release it. The [G1 setup](../README.md) installs the
scene, the controller and the reference ACT checkpoint. Run the commands below from the repository
root after setup. No training dataset is required for evaluation.

## Run A2

Check the installed inputs, then run one plain case with the standard 60-second limit.

```bash
bash scripts/g1.sh --task a2 --policy ACT/a2_reference50 --check
bash scripts/g1.sh --task a2 --policy ACT/a2_reference50 \
  --category plain --n 1 --results results/a2-probe
```

The diagnostic report is `results/a2-probe/diagnostic_summary.json`. For a complete score, use a
separate directory and omit the case and category limits.

```bash
bash scripts/g1.sh --task a2 --policy ACT/a2_reference50 --results results/a2-full
bash scripts/g1.sh --summary --results results/a2-full
```

Read `results/a2-full/evaluation_summary.json`. Check for `selected_complete`, 350 completed
cases, full coverage and zero infrastructure errors. The success fraction is `overall.success_rate`.
Repeated infrastructure errors can pause a collection. After fixing the cause, repeat the same
command with the same code, assets, checkpoint and selection to resume.

## Protocol

The [task configuration](../evaluation/tasks/g1/a2.yaml) uses the native 50 Hz policy interface.
Each observation contains two RGB views and 44 state values. The reference policy executes 16 rows
per prediction. Each row contains a 64-value SONIC motion token and 12 commanded hand values
under the `g1_sonic_cmd` contract. The [collection manifest](../evaluation/collection_releases.json)
lists the reference model (pinned revision) and its input files.

The [case generator](../evaluation/a2/protocol.py) assigns each of the 350 cases in
`unique350_v2` its own rollout and policy seeds. A, C, D and E reuse the corresponding plain
layout seeds. B uses held-out layouts. The physical starting state can vary after the controller
settles.

| Group | Cases | Variation |
| --- | ---: | --- |
| plain | 50 | Training distribution |
| A | 100 | Lighting, visual distractors, table appearance, sensor effects and camera pose |
| B | 50 | Layouts drawn from the training distribution with separate seeds |
| C | 50 | Cup scale of 0.85 or 1.15 about the bottom center |
| D | 50 | Initial arm posture |
| E | 50 | Ten scenes with five trials each |

## Success and validity

The [checker](../src/humanoid_newton/tasks/a2_checker.py) measures cup position, tray contact,
tilt, release, linear and angular speed, tray displacement and robot stability. It evaluates
the rollout independently of expert labels. A completed task failure counts in the denominator.
An invalid trajectory or failed startup needs a new attempt.

Keep the case list, protocol receipt and per-case `policy_result.json` files with the score.
Each trace must contain one more state than commands. Consecutive states are 20 ms apart.

## Historical results

The standalone [suite runner](../evaluation/task_suites/run_suite.py) supports
`--task-protocol e10_v1` for historical comparisons. That selection uses older inference seeds.
Keep its reports separate from `unique350_v2`.
