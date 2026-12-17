#!/usr/bin/env python3
"""A10 generalization scoreboard: relaxed success (the reported number) beside strict, per model and category.

Reporting rule, `a10_relaxed_v1`: a completed rollout succeeds when its final
`policy_result.json` has
  * |quality.alignment_error_m| <= 0.10 m (the trolley alongside the box) and
  * quality.lateral_displacement_m <= 0.15 m (the push stayed straight), and
  * every other recorded physical check true, except `released_at_box` (dropped from success,
    still recorded) - i.e. reference_clear, stopped, active_hands_pushed, hands_only, props_unmoved, standing.
Strict is the same with 0.05 m / 0.08 m: the task configuration's `distance_tolerance_m` / `lateral_tolerance_m`,
which the runner (evaluation/runners/trolley_v3_policy_eval.py) keeps for its own early stop and its `success` field.
Scored post hoc from each rollout's final state, so no rerun is needed. A rollout that is not `completed`
(infrastructure error, still running) is left out of the denominator.

Layout read: <root>/<category>/<model>/<trial>/policy_result.json, as evaluation/a10_dr/dr_fast.py writes it
(<root> = $HB_DR_OUT, else data/eval/a10_dr in this checkout).

    python evaluation/a10_dr/score.py [--root DIR] [--models ode,flash] [--categories base,A] [--json out.json]
"""
import argparse
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RULE = 'a10_relaxed_v1'
RELAXED, STRICT = (0.10, 0.15), (0.05, 0.08)  # (alignment |err| m, lateral m)
# Replaced by the tolerances above (alongside_box, straight) or not part of success (released_at_box).
SKIP = frozenset({'released_at_box', 'alongside_box', 'straight'})
MODELS = ('ode', 'flash', 'groot', 'act', 'fmdit', 'fastwam', 'psi0')  # dr_fast.MODELS keys
CATEGORIES = ('base', 'A', 'B', 'C', 'D', 'E')


def succeeded(result, tolerances):
    quality, checks = result['quality'], result['physical_checks']
    return (all(value for name, value in checks.items() if name not in SKIP)
            and abs(quality['alignment_error_m']) <= tolerances[0]
            and quality['lateral_displacement_m'] <= tolerances[1])


def score(root, models, categories):
    table = {}
    for model in models:
        for category in categories:
            n = relaxed = strict = 0
            for path in sorted((root / category / model).glob('*/policy_result.json')):
                try:
                    result = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue  # being written
                if result.get('status') != 'completed':
                    continue
                n += 1
                relaxed += succeeded(result, RELAXED)
                strict += succeeded(result, STRICT)
            table[(model, category)] = (relaxed, strict, n)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', type=Path,
                        default=Path(os.environ.get('HB_DR_OUT', REPO / 'data/eval/a10_dr')),
                        help='dr_fast.py output root (default: $HB_DR_OUT, else data/eval/a10_dr)')
    parser.add_argument('--models', default=','.join(MODELS), help='comma-separated dr_fast model keys')
    parser.add_argument('--categories', default=','.join(CATEGORIES), help='comma-separated categories')
    parser.add_argument('--json', type=Path, help='also write {model/category: {relaxed, strict, n}} here')
    args = parser.parse_args()
    models = [m for m in args.models.split(',') if m]
    categories = [c for c in args.categories.split(',') if c]
    table = score(args.root, models, categories)

    print(f'{args.root}: relaxed {RELAXED[0]:.2f}/{RELAXED[1]:.2f} m  [strict {STRICT[0]:.2f}/{STRICT[1]:.2f} m]')
    print(f"{'model':<9}" + ''.join(f'{c:>15}' for c in categories))
    for model in models:
        cells = []
        for category in categories:
            relaxed, strict, n = table[(model, category)]
            cells.append(f'{relaxed}/{n} [{strict}]' if n else '-')
        print(f'{model:<9}' + ''.join(f'{cell:>15}' for cell in cells))
    if args.json:
        args.json.write_text(json.dumps(dict(rule=RULE, relaxed_m=RELAXED, strict_m=STRICT, root=str(args.root),
                                             cells={f'{m}/{c}': dict(relaxed=v[0], strict=v[1], n=v[2])
                                                    for (m, c), v in table.items()}), indent=1))


if __name__ == '__main__':
    main()
