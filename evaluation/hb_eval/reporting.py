"""Score exactly the cases selected in one invocation, including skipped jobs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from collections import Counter, defaultdict

from .summary import _a10_rule, verdict, format_cells

ROOT = Path(__file__).resolve().parents[2]


def selected_outputs(spec, policy, cmd, env):
    """Resolve names from the same queue and jobs files as the worker, never by scanning old results."""
    def option(key, default=None):
        return cmd[cmd.index(key) + 1] if key in cmd else default

    runner = spec['runner']
    kind = runner['kind']
    if kind in ('task_dr', 'a10_dr'):
        category = option('--category')
        if kind == 'a10_dr':
            from evaluation.a10_dr.dr_fast import policy_and_key
            _, key = policy_and_key(policy)
        else:
            key = policy.replace('/', '_')
        folder = Path(env['HB_DR_OUT']) / category / key
        if '--seeds' in cmd:
            return [folder / f's{i+1:02d}' for i in range(int(option('--seeds')))]
        src = option('--jobs-file') or f"evaluation/{runner['suite']}/jobs/{category}_350.json"
        jobs = json.loads((ROOT / src).read_text())
        n = int(option('--limit'))
        if kind == 'a10_dr' and n < len(jobs):
            jobs = [jobs[(2*i + 1)*len(jobs)//(2*n)] for i in range(n)]
        return [folder / row[0] for row in jobs[:n]]
    folder = Path(option('--out'))
    if '--runs-json' in cmd:
        lines = json.loads(option('--runs-json'))
    else:
        lines = (folder / 'runs.txt').read_text().splitlines()
        first, last = map(int, option('--case-range').split(':'))
        if len(lines) != last - first + 1:
            raise ValueError('stale run list, use a new results folder')
    paths = []
    for row in lines:
        model, _, case = row.split()
        if model != policy or Path(case).is_absolute() or '..' in Path(case).parts:
            raise ValueError('unexpected policy or case in run list')
        paths.append(folder / case)
    return paths


def atomic_json(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=target.parent, delete=False, encoding='utf-8') as temp:
        json.dump(data, temp, ensure_ascii=True, indent=2, allow_nan=False)
        temp.write('\n')
    os.replace(temp.name, target)


class Report:
    def __init__(self, tasks, policies, args):
        self.root = (args.out or args.results).resolve()
        self.cells = defaultdict(Counter)
        self.errors = []
        self.paths = set()
        self.cases = []
        self.diagnostic = bool(args.n or args.pick or args.budget_s is not None or args.task_text is not None)
        self.options = dict(policies=policies, n=args.n, pick=args.pick, budget_s=args.budget_s, task_text=args.task_text)
        self.specs = {s['id']: s for s in tasks}
        for spec in tasks:
            for category, count in spec['categories'].items():
                if args.category and category not in args.category:
                    continue
                key = (spec['id'], policies[spec['id']], category)
                self.cells[key]['planned'] = len(args.pick.split(',')) if args.pick else args.n or count

    def count(self, spec, category, policy, cmd, env, rc):
        key = spec['id'], policy, category
        cell = self.cells[key]
        if rc:
            self.errors.append(f'{key}: runner exit {rc}')
        rule = _a10_rule() if spec['runner']['kind'] == 'a10_dr' else None
        try:
            paths = selected_outputs(spec, policy, cmd, env)
        except (OSError, ValueError, IndexError, KeyError) as exc:
            self.errors.append(f'{key}: {exc}')
            return
        for directory in paths:
            if directory in self.paths:
                self.errors.append(f'duplicate result {directory}')
                continue
            self.paths.add(directory)
            result = directory / 'policy_result.json'
            try:
                record = json.loads(result.read_text())
                value = verdict(record, rule)
                expected = (spec.get('policies') or {}).get(policy, policy)
                if isinstance(record, dict) and isinstance(record.get('policy'), str) and record['policy'] not in (policy, expected):
                    value = 'infra'
            except FileNotFoundError:
                value = 'infra' if Path(str(directory) + '.failed').exists() else 'missing'
            except (OSError, ValueError):
                value = 'infra'
            cell[value] += 1
            self.cases.append(dict(task=key[0], policy=policy, category=category,
                                   path=os.path.relpath(result, self.root), verdict=value))

    def finish(self, status):
        rows = []
        for (task, policy, cat), c in self.cells.items():
            accounted = sum(c[k] for k in ('success', 'failure', 'running', 'infra'))
            c['missing'] = max(0, c['planned'] - accounted)
            done = c['success'] + c['failure']
            rows.append(dict(task=task, policy=policy, category=cat, success=c['success'], failure=c['failure'],
                             completed=done, planned=c['planned'], infra=c['infra'], running=c['running'],
                             missing=c['missing'], success_rate=c['success']/done if done else None,
                             checker='a10_relaxed_v1' if task == 'a10' else 'runner.success'))
        print(format_cells(self.cells, self.specs))
        def totals(rows):
            counts = {k: sum(r[k] for r in rows) for k in
                      ('success', 'failure', 'completed', 'planned', 'infra', 'running', 'missing')}
            counts['success_rate'] = counts['success']/counts['completed'] if counts['completed'] else None
            return counts
        total = totals(rows)
        tasks = [dict(task=t, **totals([r for r in rows if r['task'] == t]))
                 for t in self.specs if any(r['task'] == t for r in rows)]
        full = bool(rows) and not (status or self.errors) and all(
            r['completed'] == r['planned'] and not (r['infra'] or r['running']) for r in rows)
        state = ('diagnostic' if self.diagnostic else 'selected') + ('_complete' if full else '_incomplete')
        report = dict(schema_version=1, status=state, complete=full, diagnostic=self.diagnostic,
                      selection=self.options, overall=total, tasks=tasks, categories=rows, errors=self.errors,
                      cases=self.cases)
        target = self.root / ('diagnostic_summary.json' if self.diagnostic else 'evaluation_summary.json')
        atomic_json(target, report)
        for task in tasks:
            self.print_rate(task['task'], task)
        self.print_rate(f'{state}, pooled across selected rollouts', total)
        for error in self.errors:
            print(error)
        print(f'Report saved to {target}')
        return 0 if full else 1

    @staticmethod
    def print_rate(name, c):
        rate = f"{c['success_rate']:.2%}" if c['completed'] else 'N/A'
        print(f"{name}  {c['success']}/{c['completed']}  {rate}  "
              f"coverage {c['completed']}/{c['planned']}  infra {c['infra']}  "
              f"running {c['running']}  missing {c['missing']}")
