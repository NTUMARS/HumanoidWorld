"""Ordinary cases first, then generalization, with resumable invalid retries around the shared queue."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read_results(root, rows):
    results = []
    for row in rows:
        policy, seed, name = row.split()
        path = root/name/'policy_result.json'
        value = json.loads(path.read_text()) if path.is_file() else {}
        results.append(dict(value, policy=policy, name=name, seed=int(seed),
                            invalid=bool(not path.is_file() or value.get('invalid')
                                         or value.get('infrastructure_error') or not value.get('evaluation_started'))))
    return results


def phase_verdict(results):
    if any(r['invalid'] for r in results):
        return 'infrastructure_error'
    return 'complete'


def archive_invalid(root, rows):
    """Called only between completed queue invocations; retain every attempt."""
    for result in read_results(root, rows):
        if not result['invalid']:
            continue
        name = result['name']
        flat = name.replace('/', '_')
        for path in (root/name, root/f'{name}.failed', root/f'{name}.failed_dir'):
            if path.exists():
                dest = root/'invalid_attempts'/f'{flat}_{time.time_ns()}_{path.name}'
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.rename(dest)
        claim = root/'claims'/flat
        if claim.is_dir():
            claim.rmdir()


def run(args, cases, rows, queue_args):
    from .collection_tasks import runner
    from .run_suite import REPO, TASK_TEXT, run_list
    root = args.out.resolve()
    preview = args.task == 'A2' and bool(os.environ.get('HB_PREVIEW_FIRST_FRAME'))
    summary = {}
    def phase(label, phase_rows):
        if not phase_rows:
            return 'complete'
        path = root/f'runs_{label}.txt'
        run_list(path, phase_rows)
        command = [sys.executable, '-m', 'evaluation.eval_queue', '--out', str(root), '--runs', str(path),
                   '--task', args.task_text or TASK_TEXT[args.task],
                   '--runner', runner(args.task, args.task_protocol, args.budget_s), *queue_args]
        if not any(x.partition('=')[0] == '--wait-empty-mb' for x in queue_args):
            command += ['--wait-empty-mb', '0']
        if args.dry_run:
            import shlex
            print(shlex.join(command), flush=True)
            return 'complete'
        if preview:
            # eval_queue publishes the two camera views without a scored result.
            # Do not archive successful previews or retry them as missing scores.
            code = subprocess.call(command, cwd=REPO)
            if code or not all((root/row.split()[2]/f'preview_{view}.png').is_file()
                               for row in phase_rows for view in ('ego_view', 'chest')):
                return 'infrastructure_error'
            return 'complete'
        for attempt in range(3):
            archive_invalid(root, phase_rows)
            code = subprocess.call(command, cwd=REPO)
            result = read_results(root, phase_rows)
            verdict = phase_verdict(result)
            if verdict != 'infrastructure_error':
                return verdict
            if code < 0:
                return 'infrastructure_error'
        return 'infrastructure_error'
    for policy in args.policy:
        selected = [r for r in rows if r.split()[0] == policy]
        plain = [r for r in selected if r.split()[2].rsplit('/', 1)[-1].startswith('plain')]
        general = [r for r in selected if r not in plain]
        tag = policy.replace('/', '_')
        # Failures never end a run early: the report needs its complete denominator even for a weak policy.
        # Only infrastructure errors pause the collection.
        verdict = phase(tag+'_plain', plain)
        if verdict == 'complete':
            verdict = phase(tag+'_generalization', general)
        summary[policy] = dict(status=verdict)
        if not args.dry_run and not preview:
            results = read_results(root, selected)
            groups = {}
            for case, row in zip(cases, selected, strict=True):
                group = groups.setdefault(case['category'], dict(planned=0, valid=0, success=0, invalid=0))
                group['planned'] += 1
                item = next(x for x in results if x['name'] == row.split()[2])
                exists = (root/item['name']/'policy_result.json').is_file()
                group['invalid'] += int(exists and item['invalid'])
                group['valid'] += int(not item['invalid'])
                group['success'] += int(not item['invalid'] and bool(item.get('success')))
            summary[policy]['groups'] = groups
            (root/'SUMMARY.json').write_text(json.dumps(summary, indent=2)+'\n')
            if verdict != 'complete':
                (root/f'paused_{tag}.json').write_text(json.dumps(dict(policy=policy, reason=verdict))+'\n')
    return 2 if any(x['status'] == 'infrastructure_error' for x in summary.values()) else 0
