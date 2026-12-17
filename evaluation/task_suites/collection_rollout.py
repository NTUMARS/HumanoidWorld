"""Execute a registered A2/A26 case and emit the common queue result schema."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

from .collection_tasks import case_table


@contextmanager
def controller_endpoint():
    """Reserve loopback endpoints across concurrent host-network workers."""
    from evaluation.controller_network import reserve_controller
    lease = None
    while lease is None:
        for domain in range(180, 200):
            lease = reserve_controller(domain, base=6500)
            if lease is not None:
                break
        if lease is None:
            time.sleep(2.)
    values = dict(SONIC_DDS_DOMAIN=str(domain), SONIC_ZMQ_PORT=str(6500+2*domain),
                  SONIC_ZMQ_OUT_PORT=str(6501+2*domain))
    previous = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield values
    finally:
        for k, value in previous.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value
        lease.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-id', choices=['A2', 'A26'], required=True)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--case-id', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--task-text', required=True)
    parser.add_argument('--budget-s', type=float, default=60.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    case_id = args.case_id.rsplit('/', 1)[-1]
    case, = [r for r in case_table(args.task_id, args.protocol) if r['case_id'] == case_id]
    if args.seed != case['scene_seed']:
        parser.error('Queue seed differs from the published case')
    if args.task_id == 'A2':
        from evaluation.a2.rollout import main as run
        command = ['--case', case_id, '--protocol-version', args.protocol]
    else:
        from evaluation.a26.rollout import main as run
        command = ['--seed', str(args.seed), '--generalization', '--generalization-version', 'v3',
                   '--task-config', 'a26_turn_on_light_wide20']
    command += ['--policy', args.policy, '--task-text', args.task_text,
                '--budget-s', str(args.budget_s), '--output', str(args.output)]
    argv = sys.argv
    error = None
    from .collection_startup import prepare as prepare_startup
    reference,motion=prepare_startup(args.task_id)
    old_reference=os.environ.get('HB_SONIC_REFERENCE_DIR')
    os.environ['HB_SONIC_REFERENCE_DIR']=str(reference)
    try:
        sys.argv = [argv[0], *command]
        with controller_endpoint() as endpoint:
            try:
                run()
            except SystemExit as exc:
                if exc.code not in (None, 0, 1):
                    error = f'Native runner exit {exc.code}'
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        sys.argv = argv
        if old_reference is None:os.environ.pop('HB_SONIC_REFERENCE_DIR',None)
        else:os.environ['HB_SONIC_REFERENCE_DIR']=old_reference
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.task_id == 'A2' and os.environ.get('HB_PREVIEW_FIRST_FRAME'):
        # A preview intentionally has no policy actions, trace or score.
        path = output/'preview_result.json'
        report = json.loads(path.read_text()) if path.is_file() else {}
        if (error or report.get('invalid') or report.get('mode') != 'preview'
                or report.get('stop_reason') != 'preview complete'
                or not all((output/f'preview_{view}.png').is_file() for view in ('ego_view', 'chest'))):
            print(error or report.get('error') or 'Incomplete A2 preview', file=sys.stderr)
            return 2
        return 0
    native = output/('result.json' if args.task_id == 'A2' else 'policy_result.json')
    result = json.loads(native.read_text()) if native.is_file() else {}
    infrastructure = result.get('infrastructure_error') or result.get('error') or error
    started = bool(result.get('evaluation_started'))
    invalid = bool(result.get('invalid') or infrastructure or not started)
    if not invalid:
        from .collection_trace import validate
        try:
            result['trace_validation']=validate(output)
            from .collection_startup import verify as verify_startup
            result['startup_reference']=verify_startup(output,motion)
        except (ValueError,KeyError,OSError) as exc:
            invalid=True
            infrastructure=f'Trace validation: {type(exc).__name__}: {exc}'
    result.update(success=bool(result.get('success')) and not invalid, invalid=invalid,
                  infrastructure_error=infrastructure if invalid else None,
                  evaluation_started=started, queue_case=case,
                  frame_fps=50, controller_endpoint=locals().get('endpoint'),
                  scope='standard' if args.budget_s == 60 else 'diagnostic_budget')
    if not isinstance(result.get('wall_s'), dict):
        result['wall_s'] = {'total': result.get('wall_s')}
    (output/'policy_result.json').write_text(json.dumps(result, indent=2)+'\n')
    return 2 if invalid else 0


if __name__ == '__main__':
    import faulthandler
    faulthandler.enable()
    os.environ.setdefault('PYTHONFAULTHANDLER', '1')
    status = main()
    print(f'Collection runner finished cleanup and validation, status={status}', flush=True)
    raise SystemExit(status)
