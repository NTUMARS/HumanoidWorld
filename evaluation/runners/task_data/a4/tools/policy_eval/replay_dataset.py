"""Replay episodes of the a4 expert dataset through the evaluation interface (evaluation/runners/a4_policy_eval.py
--replay-episode): the interface's check with the training data. Each episode is reset with its own seed (the start
must come out as the dataset records it) and its recorded action rows drive the robot open loop, as a policy's rows
would; the task's own reward judges it, with the grip pin as the task's configuration has it (on: the
environment the data were collected in; the recorded hand does not hold the garment without it). LANES at a time, each in its own `bwrap --unshare-net` (a private loopback for
SONIC's DDS; $HB_ROLLOUT_WRAPPER replaces it, as in evaluation/eval_queue.py).

    .venv_sim/bin/python evaluation/runners/task_data/a4/tools/policy_eval/replay_dataset.py --dataset <a4 dataset> \\
        --output data/eval/a4/replay/<name> [--episodes 0-99] [--lanes 2] [--no-views] [--policy <Policy>/<checkpoint>]

--no-views: the action side only (no rendering). Without it every query frame's views are rendered and compared with
the dataset's video and state; with --policy the policy is
also asked in shadow at those frames, with the interface's observation and with the dataset's (each run starts its own
policy server). An episode whose policy_result.json exists is skipped (resumable); a run without one is started again.
The summary (summary.json, summary.md) is rewritten after every finished episode. Extra runner options follow ``--``.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
RUNNER = 'evaluation/runners/a4_policy_eval.py'
PY_PATH = 'src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation'


def parse_range(text):
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


def wrapper():
    if os.environ.get('HB_ROLLOUT_WRAPPER'):
        return shlex.split(os.environ['HB_ROLLOUT_WRAPPER'])
    return ['bwrap', '--dev-bind', '/', '/', '--unshare-net', '--']


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values)/len(values), 4) if values else None


def measured(result):
    """The runner's task record (absent after an error: the report's ``task`` is then still the task id)."""
    return result['task'] if isinstance(result.get('task'), dict) else {}


def errored(run):
    """Whether a finished run is invalid (an error stop, grey views): re-run with the same episode."""
    f = run/'policy_result.json'
    if not f.exists():
        return False
    try:
        r = json.loads(f.read_text())
    except json.JSONDecodeError:
        return True
    return r.get('error') is not None or bool(r.get('invalid')) or 'success' not in r


def set_aside(output, run):
    """An invalid run's folder and log moved to <output>/invalid/ (kept as evidence, never counted)."""
    aside = output/'invalid'
    aside.mkdir(exist_ok=True)
    n = sum(1 for _ in aside.glob(run.name + '_*'))
    shutil.move(str(run), str(aside/f'{run.name}_{n}'))
    log = output/f'{run.name}.log'
    if log.exists():
        shutil.move(str(log), str(aside/f'{run.name}_{n}.log'))


def summarize(output, episodes):
    rows = []
    for e in episodes:
        f = output/f'ep{e:03d}'/'policy_result.json'
        if f.exists():
            try:
                rows.append(json.loads(f.read_text()))
            except json.JSONDecodeError:
                pass
    done = [r for r in rows if r.get('error') is None and not r.get('invalid') and 'success' in r]
    ok = [r for r in done if r['success']]
    failed = {}
    for r in done:
        if not r['success']:
            for name, value in (r.get('checks_at_end') or {}).items():
                if not value:
                    failed[name] = failed.get(name, 0) + 1
    times = sorted(r['success_time_s'] for r in ok if r.get('success_time_s') is not None)
    comparisons = [r['replay_comparison'] for r in done if r.get('replay_comparison')]
    observed = [r['observation_check'] for r in done if r.get('observation_check')]
    shadow = [r['shadow_policy'] for r in done if r.get('shadow_policy')]
    # the base's distance from the recorded one at the episode's last recorded frame, by outcome (the dataset marks
    # success on its last frame only, so the success frames themselves do not compare)
    end = {name: [r['replay_comparison']['base_xy_err_m']['end'] for r in done
                  if r.get('replay_comparison') and bool(r['success']) == won] for name, won in (('success', True), ('failure', False))}
    summary = dict(
        dataset=rows[0].get('dataset') if rows else None,
        grip_pin=sorted({str(r.get('grip_pin')) for r in rows}), episodes_requested=len(episodes), finished=len(rows),
        valid=len(done), errors={r['replay_episode']: r.get('error') or r.get('invalid') for r in rows if r not in done},
        success=len(ok), success_rate=round(len(ok)/len(done), 4) if done else None,
        failed_episodes=sorted(r['replay_episode'] for r in done if not r['success']),
        failed_checks=failed, success_time_s=dict(median=times[len(times)//2], min=times[0], max=times[-1]) if times else None,
        start_equal_to_dataset=[sum(bool((r.get('start_matches_dataset') or {}).get('equal')) for r in done), len(done)],
        against_recorded_states=dict(
            base_xy_err_max_m=dict(mean=mean([c['base_xy_err_m']['max'] for c in comparisons]),
                                   max=max([c['base_xy_err_m']['max'] for c in comparisons], default=None)),
            base_xy_err_first_frame_m=dict(mean=mean([c['base_xy_err_first_frame_m'] for c in comparisons]),
                                           max=max([c['base_xy_err_first_frame_m'] for c in comparisons], default=None)),
            body_q_err_max_rad=dict(mean=mean([c['body_q_err_rad']['max'] for c in comparisons]),
                                    max=max([c['body_q_err_rad']['max'] for c in comparisons], default=None)),
            rack_err_max_m=dict(mean=mean([c['rack_err_m']['max'] for c in comparisons]),
                                max=max([c['rack_err_m']['max'] for c in comparisons], default=None)),
            base_xy_err_end_m={name: dict(n=len(v), mean=mean(v), max=max(v, default=None)) for name, v in end.items()},
        ) if comparisons else None,
        observation_check=dict(
            episodes=len(observed),
            **{view: dict(mean_abs_difference=mean([o[view]['mean_abs_difference']['mean'] for o in observed]),
                          mean_abs_difference_first_frame=mean([o[view]['mean_abs_difference_first_frame'] for o in observed]),
                          mean_rgb_live=[mean([o[view]['mean_rgb_live'][c] for o in observed]) for c in range(3)],
                          mean_rgb_dataset=[mean([o[view]['mean_rgb_dataset'][c] for o in observed]) for c in range(3)])
               for view in ('ego_view', 'chest')},
            state_abs_max_first_frame={key: max(o['state_abs_max_first_frame'][key] for o in observed)
                                       for key in ('body_rad', 'hands', 'gravity')},
        ) if observed else None,
        shadow_policy=dict(
            policy=next((r.get('policy') for r in done if r.get('shadow_policy')), None), episodes=len(shadow),
            queries=sum(s['queries'] for s in shadow),
            **{source: {key: mean([s[source][key] for s in shadow]) for key in ('token_rmse', 'token_cos', 'hand_abs_max')}
               for source in ('live', 'dataset', 'live_vs_dataset')},
        ) if shadow else None,
        per_episode={r['replay_episode']: dict(
            seed=r['seed'], success=r.get('success'), success_time_s=r.get('success_time_s'),
            stop_reason=r.get('error') or r.get('invalid') or r.get('stop_reason'),
            stages=[e['name'] for e in r.get('stages', [])],
            min_hand_to_garment_m=measured(r).get('min_hand_to_garment_m'),
            grip_pin=r.get('grip_pin'), max_pinned=measured(r).get('max_pinned'),
            max_rack_moved_m=measured(r).get('max_rack_moved_m'), max_rack_tilt_deg=measured(r).get('max_rack_tilt_deg'),
            base_xy_err_max_m=(r.get('replay_comparison') or {}).get('base_xy_err_m', {}).get('max'),
            failed_checks=[k for k, v in (r.get('checks_at_end') or {}).items() if not v]) for r in rows})
    (output/'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    lines = ['# a4 dataset replay through the evaluation interface', '',
             f'- dataset: {summary["dataset"]}', f'- grip pin: {summary["grip_pin"]}',
             f'- finished {len(rows)}/{len(episodes)}, valid {len(done)}, errors or invalid {len(summary["errors"])}',
             f'- success {len(ok)}/{len(done)}' + (f' ({100*len(ok)/len(done):.1f} %)' if done else ''),
             f'- the reset drew the dataset\'s start: {summary["start_equal_to_dataset"][0]}/{len(done)}',
             f'- success time (s): {summary["success_time_s"]}',
             f'- failed episodes: {summary["failed_episodes"]}; their failed checks: {failed}',
             f'- against the recorded states: {json.dumps(summary["against_recorded_states"])}']
    if observed:
        lines.append(f'- observation check: {json.dumps(summary["observation_check"])}')
    if shadow:
        lines.append(f'- shadow policy: {json.dumps(summary["shadow_policy"])}')
    (output/'summary.md').write_text('\n'.join(lines) + '\n')
    return summary


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--episodes', default='0-99')
    p.add_argument('--lanes', type=int, default=2)
    p.add_argument('--no-views', action='store_true')
    p.add_argument('--policy', help='ask this registered policy in shadow (needs the views)')
    p.add_argument('--stagger-s', type=float, default=60., help='between two starts (SONIC start-up needs the CPU)')
    p.add_argument('--retries', type=int, default=2, help='re-runs of an episode whose run was invalid (an error)')
    p.add_argument('--summary-only', action='store_true')
    args = p.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes = parse_range(args.episodes)
    if args.summary_only:
        print(json.dumps(summarize(output, episodes), indent=1)[:6000])
        return
    sys.path.insert(0, str(REPO/'src'))
    from humanoid_newton.cli.hb import real_robot_block
    if real_robot_block('replay'):
        raise SystemExit(75)
    for e in episodes:  # invalid runs of an earlier call: aside, run again
        if errored(output/f'ep{e:03d}'):
            set_aside(output, output/f'ep{e:03d}')
    todo = [e for e in episodes if not (output/f'ep{e:03d}'/'policy_result.json').exists()]
    attempts = {}
    python = str(REPO/(os.environ.get('HB_PYTHON') or '.venv_sim/bin/python'))
    env = dict(os.environ, PXR_WORK_THREAD_LIMIT='1', PYTHONPATH=PY_PATH,
               CYCLONEDDS_HOME=str(REPO/'whole_body_controller/runtime/cyclonedds'))
    # SONIC's start-up deadline (default 120 s; the scene build alone takes about 100 s on a busy machine, and a run
    # that misses it is invalid and run again): 600 s as on the 4090 nodes (env/task_env.py)
    env.setdefault('HB_SONIC_STARTUP_TIMEOUT_S', '600')
    lanes = {}
    print(f'{len(todo)} episodes to run, {args.lanes} lanes', flush=True)
    while todo or lanes:
        for lane, (e, proc, log, started) in list(lanes.items()):
            if proc.poll() is not None:
                log.close()
                del lanes[lane]
                run = output/f'ep{e:03d}'
                if (errored(run) or not (run/'policy_result.json').exists()) and attempts.get(e, 0) < args.retries:
                    attempts[e] = attempts.get(e, 0) + 1
                    print(f'{time.strftime("%H:%M:%S")} ep{e:03d} invalid (exit {proc.returncode}): run again '
                          f'({attempts[e]} of {args.retries})', flush=True)
                    if run.exists():
                        set_aside(output, run)
                    todo.append(e)
                    continue
                s = summarize(output, episodes)
                print(f'{time.strftime("%H:%M:%S")} ep{e:03d} exit {proc.returncode} {time.time() - started:.0f} s; '
                      f'success {s["success"]}/{s["valid"]}', flush=True)
        free = [i for i in range(args.lanes) if i not in lanes]
        while todo and free:
            lane, e = free.pop(0), todo.pop(0)
            run = output/f'ep{e:03d}'
            if run.exists():  # a run killed before its result: start it again
                shutil.rmtree(run)
            cmd = wrapper() + [python, '-u', RUNNER, '--replay-episode', str(e), '--dataset', args.dataset,
                               '--output', str(run)]
            cmd += (['--no-views'] if args.no_views else []) + (['--policy', args.policy] if args.policy else []) + extra
            log = (output/f'ep{e:03d}.log').open('w')
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            lanes[lane] = (e, proc, log, time.time())
            time.sleep(args.stagger_s)
        time.sleep(5)
    print('REPLAY_DONE', json.dumps(summarize(output, episodes), indent=1)[:6000], flush=True)


if __name__ == '__main__':
    main()
