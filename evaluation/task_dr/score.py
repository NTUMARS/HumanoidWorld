#!/usr/bin/env python3
"""Scoreboard of a task suite run by evaluation/task_dr/dr_fast.py: successes / completed rollouts per model and
category, and the standard 350-rollout total where every category is complete.

    python evaluation/task_dr/score.py --suite b17_tray [--root DIR] [--models a,b] [--json out.json] [--failures]

Success is the runner's (evaluation/runners/task_policy_eval.py, rule task_run_reward_v1: the task's own checker).
A rollout that is not `completed` (infrastructure error, still running) is left out of the denominator and listed
as invalid: re-run it (dr_fast.py skips completed rollouts). Layout read: <root>/<category>/<model>/<trial>/.
"""
import argparse
import collections
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CATEGORIES = ('plain', 'A', 'B', 'C', 'D', 'E')
EXPECTED = dict(plain=50, A=100, B=50, C=50, D=50, E=50)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--suite', required=True, help='suite folder name under evaluation/ (b17_tray, ...)')
    parser.add_argument('--root', type=Path, default=None, help='dr_fast.py output root (default: $HB_DR_OUT, else data/eval/<suite>)')
    parser.add_argument('--models', default=None)
    parser.add_argument('--categories', default=None)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--failures', action='store_true', help='also count the stop reasons and failed predicates')
    args = parser.parse_args()
    root = args.root or Path(os.environ.get('HB_DR_OUT', REPO/'data/eval'/args.suite))
    jobs = REPO/'evaluation'/args.suite/'jobs'
    categories = [c for c in (args.categories.split(',') if args.categories else CATEGORIES)
                  if (jobs/f'{c}_350.json').exists() or (root/c).is_dir()]
    models = args.models.split(',') if args.models else sorted({p.name for c in categories for p in (root/c).glob('*') if p.is_dir()})
    cells, reasons = {}, collections.defaultdict(collections.Counter)
    for model in models:
        for category in categories:
            n = ok = invalid = 0
            for path in sorted((root/category/model).glob('*/policy_result.json')):
                try:
                    result = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                if result.get('status') != 'completed':
                    invalid += result.get('status') == 'infrastructure_error'
                    continue
                n += 1
                ok += bool(result['success'])
                if not result['success']:
                    reasons[model][f"stop: {str(result.get('stop_reason'))[:40]}"] += 1
                    for p in (result.get('task_reward_detail') or {}).get('predicates', []):
                        if not p['value']:
                            reasons[model][f"predicate: {p['name']}"] += 1
            jobs_file = jobs/f'{category}_350.json'
            planned = len(json.loads(jobs_file.read_text())) if jobs_file.exists() else EXPECTED.get(category)
            cells[(model, category)] = dict(success=ok, n=n, invalid=invalid, planned=planned)
    print(f'{root}  (rule task_run_reward_v1; success/completed, * = incomplete)')
    print(f"{'model':<12}" + ''.join(f'{c:>12}' for c in categories) + f"{'total':>14}")
    for model in models:
        row, done = [], True
        for category in categories:
            c = cells[(model, category)]
            full = c['n'] == c['planned']
            done &= full
            row.append(f"{c['success']}/{c['n']}" + ('' if full else '*') if c['n'] else '-')
        s, n = (sum(cells[(model, c)][k] for c in categories) for k in ('success', 'n'))
        print(f'{model:<12}' + ''.join(f'{cell:>12}' for cell in row) + f"{f'{s}/{n}' + ('' if done else '*'):>14}"
              + (f'  {100*s/n:.1f} %' if n else ''))
        if args.failures and reasons[model]:
            print('   ' + '; '.join(f'{k} x{v}' for k, v in reasons[model].most_common(12)))
    if args.json:
        args.json.write_text(json.dumps(dict(rule='task_run_reward_v1', suite=args.suite, root=str(root),
                             cells={f'{m}/{c}': v for (m, c), v in cells.items()}), indent=1) + '\n')


if __name__ == '__main__':
    main()
