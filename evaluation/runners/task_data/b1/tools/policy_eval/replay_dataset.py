"""Replay episodes of the b1 expert dataset v2 through evaluation/runners/b1_gen_eval.py --replay-episode (the standard
SONIC, the task's own environment): the environment check (does the recorded open-loop action reproduce the recorded
success here?). LANES at a time, each lane on its own SONIC DDS domain and ports (SONIC_DDS_DOMAIN; no bwrap needed).

    python evaluation/runners/task_data/b1/tools/policy_eval/replay_dataset.py --dataset30 <...-v2-30hz> --dataset50 <...-v2-50hz> \\
        --output data/eval/b1/replay_v2_all [--lanes 6] [--episodes 0-199] [--domain0 160]

An episode whose policy_result.json exists is skipped (resumable); a failed run keeps its policy_result.json and log (re-run it by
deleting its folder: never replaced by another episode). The summary (summary.json, summary.md) is rewritten after every
finished episode: success rate, success time, the failed predicates and the deviation from the recorded states.
Extra runner options follow ``--`` (e.g. ``-- --token-rate 30``).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
RUNNER = REPO/'evaluation/runners/b1_gen_eval.py'


def parse_range(text):
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


def summarize(output, episodes):
    rows = []
    for e in episodes:
        f = output/f'ep{e:03d}'/'policy_result.json'
        if f.exists():
            try:
                rows.append(json.loads(f.read_text()))
            except json.JSONDecodeError:
                pass
    done = [r for r in rows if not any(r.get(k) for k in ('error', 'invalid', 'reward_error'))
            and r.get('layout_verified') and r.get('actions_verified')
            and r.get('replayed_ticks', 0) > 0 and r.get('queries') == 0
            and r.get('replay_comparison') and 'success' in r]
    ok = [r for r in done if r['success']]
    failed = {}
    for r in done:
        if not r['success']:
            for p in (r.get('reward') or {}).get('predicates', []):
                if not p['value']:
                    failed[p['name']] = failed.get(p['name'], 0) + 1
    times = sorted(r['success_time_s'] for r in ok if r.get('success_time_s') is not None)
    summary = dict(episodes_requested=len(episodes), finished=len(rows), valid=len(done),
                   errors={r['replay_episode']: r.get('error') or r.get('invalid') or r.get('reward_error')
                           or 'incomplete replay' for r in rows if r not in done},
                   success=len(ok), success_rate=round(len(ok)/len(done), 4) if done else None,
                   success_time_s=dict(median=times[len(times)//2], max=times[-1]) if times else None,
                   failed_predicates=failed,
                   per_episode={r['replay_episode']: dict(seed=r['seed'], success=r.get('success'),
                                                         success_time_s=r.get('success_time_s'),
                                                         token_rate=r.get('token_rate'), hand_source=r.get('hand_source'),
                                                         ticks=r.get('replayed_ticks'), stop=r.get('stop_reason'),
                                                         stages=[e['name'] for e in r.get('stages', [])],
                                                         rice_err_max_m=(r.get('replay_comparison') or {}).get('rice_err_m', {}).get('max'),
                                                         base_err_max_m=(r.get('replay_comparison') or {}).get('base_xy_err_m', {}).get('max'))
                                for r in rows})
    (output/'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    lines = [f'# b1 v2 replay on the standard SONIC', '',
             f'- finished {len(rows)}/{len(episodes)}, valid {len(done)}, errors {len(summary["errors"])}',
             f'- success {len(ok)}/{len(done)}' + (f' ({100*len(ok)/len(done):.1f} %)' if done else ''),
             f'- success time (s): {summary["success_time_s"]}', f'- failed predicates: {failed}']
    (output/'summary.md').write_text('\n'.join(lines) + '\n')
    return summary


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset30', required=True)
    p.add_argument('--dataset50', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--lanes', type=int, default=1)
    p.add_argument('--episodes', default='0-199')
    p.add_argument('--domain0', type=int, default=160, help='first lane DDS domain (lane i: domain0 + i)')
    p.add_argument('--python', default=str(REPO/'.venv_sim/bin/python'))
    p.add_argument('--wrapper', default=None, help='optional launcher script run before the runner (host workaround)')
    args = p.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes = parse_range(args.episodes)
    if not episodes or len(set(episodes)) != len(episodes) or args.lanes < 1 or min(episodes) < 0 or max(episodes) >= 200:
        p.error('Use distinct episode IDs 0-199 and at least one lane')
    spec = dict(dataset30=str(Path(args.dataset30).resolve()), dataset50=str(Path(args.dataset50).resolve()),
                extra=extra)
    receipt = output/'replay_inputs.json'
    if '--policy' in extra or '--seed' in extra:
        p.error('No policy or seed overrides are allowed in expert replay')
    if receipt.exists():
        if json.loads(receipt.read_text()) != spec:
            p.error('Replay settings changed. Choose a fresh output folder.')
    elif any(output.glob('ep*/policy_result.json')):
        p.error('Previous results have no replay input record. Choose a fresh output folder.')
    else:
        receipt.write_text(json.dumps(spec, indent=2) + '\n')
    todo = [e for e in episodes if not (output/f'ep{e:03d}'/'policy_result.json').exists()]
    env = dict(os.environ, PXR_WORK_THREAD_LIMIT='1',
               PYTHONPATH='src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:'
                          'evaluation/runners:evaluation')
    lanes = {}
    print(f'{len(todo)} episodes to run, {args.lanes} lanes', flush=True)
    while todo or lanes:
        for lane, (e, proc, log, started) in list(lanes.items()):
            if proc.poll() is not None:
                log.close()
                del lanes[lane]
                s = summarize(output, episodes)
                print(f'{time.strftime("%H:%M:%S")} ep{e:03d} exit {proc.returncode} {time.time() - started:.0f} s; '
                      f'success {s["success"]}/{s["valid"]}', flush=True)
        free = [i for i in range(args.lanes) if i not in lanes]
        while todo and free:
            lane, e = free.pop(0), todo.pop(0)
            run = output/f'ep{e:03d}'
            if run.exists():  # Keep evidence from an interrupted run.
                suffix = f'.incomplete-{time.time_ns()}'
                run.rename(run.with_name(run.name + suffix))
                old_log = output/f'ep{e:03d}.log'
                if old_log.exists():
                    old_log.rename(old_log.with_name(old_log.name + suffix))
            cmd = [args.python, '-u'] + ([args.wrapper] if args.wrapper else []) + [
                str(RUNNER), '--replay-episode', str(e), '--dataset30', spec['dataset30'], '--dataset50', spec['dataset50'],
                '--output', str(run)] + extra
            log = (output/f'ep{e:03d}.log').open('w')
            proc = subprocess.Popen(cmd, cwd=REPO, env=dict(env, SONIC_DDS_DOMAIN=str(args.domain0 + lane)),
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            lanes[lane] = (e, proc, log, time.time())
            if args.lanes > 1:
                time.sleep(20)  # stagger concurrent scene builds
        time.sleep(5)
    summary = summarize(output, episodes)
    print('done', json.dumps(summary, indent=1)[:2000], flush=True)
    if summary['valid'] != len(episodes):
        raise SystemExit('Missing or invalid B1 replays. Inspect the episode logs.')


if __name__ == '__main__':
    main()
