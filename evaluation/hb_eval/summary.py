"""Success table over every runner's results: task x policy x category -> successes / completed rollouts.

Every runner writes one ``policy_result.json`` per rollout; this reads them where ``evaluation/run.py`` puts them:

    results/eval/<task>/<Policy__checkpoint>/<category>/<run>/policy_result.json   queue, queue_cases
    results/eval/<task>/<policy>/<category>/[caseNNN/]<family>/<ckpt>/<case>/policy_result.json  task_suites
    results/eval/<task>/<Policy__checkpoint>/<category>/<run>.failed                queue: the runner died
    results/work/<task>/<category>/<model>/<trial>/policy_result.json              task_dr, a10_dr ($HB_DR_OUT)

Only completed rollouts count. A rollout whose result says ``status: infrastructure_error``, carries an ``error``
without a success verdict, or left only ``<run>.failed`` is an infrastructure error: it is listed in its own column,
is neither a success nor a failure, and should be re-run (the runners skip completed rollouts). A10 is scored with
its reporting rule ``a10_relaxed_v1`` (evaluation/a10_dr/score.py).
"""
from __future__ import annotations

import collections
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = ('plain', 'A', 'B', 'C', 'D', 'E')


def _a10_rule():
    spec = importlib.util.spec_from_file_location('hb_a10_score', ROOT / 'evaluation/a10_dr/score.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def checked(result):
        checks = result['physical_checks']
        for name in ('reference_clear', 'stopped', 'active_hands_pushed', 'hands_only', 'props_unmoved', 'standing'):
            if not isinstance(checks[name], bool):
                raise TypeError(name)
        return module.succeeded(result, module.RELAXED)
    return checked


def verdict(result: dict, a10=None) -> str:
    """'success', 'failure', 'infra' or 'running' for one policy_result.json."""
    if not isinstance(result, dict):
        return 'infra'
    if (any(result.get(k) for k in ('invalid', 'error', 'infrastructure_error', 'finalization_error', 'grey_frames'))
            or result.get('evaluation_started') is False
            or str(result.get('stop_reason', '')).lower().startswith('error:')):
        return 'infra'
    status = result.get('status')
    if status is not None and status != 'completed':
        return 'infra' if status in ('invalid', 'error', 'failed', 'infrastructure_error') else 'running'
    if a10 is not None:
        if status != 'completed':
            return 'infra'
        try:
            return 'success' if a10(result) else 'failure'
        except (KeyError, TypeError):
            return 'infra'
    success = result.get('success')
    if not isinstance(success, bool):
        return 'infra' if result.get('error') else 'running'
    return 'success' if success else 'failure'


def collect(results: Path, tasks: dict) -> dict:
    """{(task, policy, category): Counter(success, failure, infra, running)}."""
    cells = collections.defaultdict(collections.Counter)
    a10 = None
    # Only the known layouts. Never descend into retry archives or failed snapshots.
    seen = {}
    for folder in sorted(results.glob('eval/*/*/*')):
        task, encoded, category = folder.parts[-3:]
        if (tasks and task not in tasks) or category not in ORDER:
            continue
        kind = (tasks.get(task, {}).get('runner') or {}).get('kind')
        patterns = ['*']
        if kind in (None, 'task_suites'):
            patterns.extend(('*/*/*', 'case[0-9][0-9][0-9]/*/*/*'))
        for pattern in patterns:
            for run in folder.glob(pattern):
                parts = run.relative_to(folder).parts
                if (any(p.startswith(('.', '_srv')) or p in ('invalid_attempts', 'logs', 'claims')
                        or p.endswith(('.failed_dir', '.partial')) for p in parts)
                        or (len(parts) > 1 and '__'.join(parts[-3:-1]) != encoded)):
                    continue
                if run.name.endswith('.failed'):
                    name, state = run.name[:-7], 'infra'
                elif run.is_dir() and (run/'policy_result.json').is_file():
                    name, state = run.name, _read(run/'policy_result.json', None)
                else:
                    continue
                policy = '/'.join(parts[-3:-1]) if len(parts) > 1 else encoded.replace('__', '/', 1)
                key = (task, policy, category, name)
                # Prefer the regular complete result over a diagnostic --pick copy.
                if seen.get(key) not in ('success', 'failure'):
                    seen[key] = state
    for (task, policy, category, name), state in seen.items():
        cells[task, policy, category][state] += 1
    for path in sorted(results.glob('work/*/*/*/*/policy_result.json')):
        task, category, model = path.parts[-5], path.parts[-4], path.parts[-3]
        if (tasks and task not in tasks) or category.startswith('_'):
            continue
        spec = tasks.get(task, {})
        kind = (spec.get('runner') or {}).get('kind')
        if kind == 'a10_dr':
            a10 = a10 or _a10_rule()
            if category == spec['runner']['plain']['category']:
                category = 'plain'
            policy = (spec.get('policies') or {}).get(model, model.replace('~', '/', 1))
        elif kind == 'task_dr' or not spec:
            try:
                original = json.loads(path.read_text()).get('policy')
            except (OSError, ValueError, AttributeError):
                original = None
            policy = original if isinstance(original, str) else model.replace('_', '/', 1)
        else:
            continue  # e.g. the old C6 plain-only layout
        cells[(task, policy, category)][_read(path, a10 if kind == 'a10_dr' else None)] += 1
    return cells


def _read(path: Path, a10) -> str:
    try:
        return verdict(json.loads(path.read_text()), a10)
    except (OSError, ValueError):
        return 'running'   # being written


def table(results: Path, tasks: dict) -> str:
    cells = collect(results, tasks)
    if not cells:
        return f'no policy_result.json under {results}/eval or {results}/work'
    return f'{results} (all discovered results)\n' + format_cells(cells, tasks)


def format_cells(cells, tasks):
    task_width = max(16, max((len(task) for task, _, _ in cells), default=0) + 2)
    policy_width = max(38, max((len(policy) for _, policy, _ in cells), default=0) + 2)
    lines = ['Success rate over completed rollouts. Missing and invalid cases are excluded.',
             f"{'task':<{task_width}}{'policy':<{policy_width}}{'category':<10}{'success':>8}{'completed':>11}{'rate':>8}"
             f"{'infra':>7}{'running':>9}{'missing':>9}{'planned':>9}"]
    key = lambda k: (k[0], k[1], ORDER.index(k[2]) if k[2] in ORDER else 99, k[2])
    for task, policy, category in sorted(cells, key=key):
        c = cells[(task, policy, category)]
        done = c['success'] + c['failure']
        rate = f"{100 * c['success'] / done:.2f}%" if done else 'N/A'
        planned = c.get('planned', (tasks.get(task, {}).get('categories') or {}).get(category, ''))
        missing = max(0, planned - done - c['infra'] - c['running']) if isinstance(planned, int) else ''
        lines.append(f"{task:<{task_width}}{policy:<{policy_width}}{category:<10}{c['success']:>8}{done:>11}{rate:>8}"
                     f"{c['infra']:>7}{c['running']:>9}{missing!s:>9}{planned!s:>9}")
    return '\n'.join(lines)
