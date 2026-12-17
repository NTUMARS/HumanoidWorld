"""queue_h2_rollout.py (MLP): one H2 + Sharpa closed-loop rollout (A17 bottle cap / A18 pour, cropped-v4
checkpoints of evaluation/baselines: ODE-MLP, FLASH) as an evaluation/eval_queue.py run, so the H2 protocol runs from
the same OUT folders (runs.txt / runner.txt / task.txt / claims) as the G1 tasks.

    queue_h2_rollout.py --suite plain|gen --task bottle|pour --policy ODEMLP_H2/a17cr4_s5000 --seed N --output DIR
        [--first-history zeros|state]

--suite plain: protocol episode N of the unperturbed 50 (h2_sharpa_cropped_eval.py --mode random: layout seed 1000 + N,
               policy seed 200000 + N).
--suite gen:   trial N of the protocol-v2 generalization suite (300 trials: a 0-99, b 100-149, c 150-199, d 200-249,
               e 250-299; h2_policy_generalization_bottle.py for bottle, h2_policy_generalization_eval.py for pour),
               through its cropped runner (--runner cropped).
The checkpoint, model kind and dataset copy come from evaluation/policy/<Policy>/deploy.yml (keys path, h2_model,
h2_task, h2_dataset; optional `execution: frame_rate | control_rate`, passed to the adapter as --adapter-option: FLASH
defaults to control_rate, the polynomial evaluated at every 500 Hz physics step;
evaluation/control_rate.py). The runner gets --dataset (the cropped-v4 meta/trim.json gives the arm feed-forward times),
--no-demo and the card of CUDA_VISIBLE_DEVICES. The shared server the queue starts for <Policy> is a placeholder (the
H2 runner starts its own h2_sharpa_policy_server.py with h2_policy_adapters/baseline.py).

A rollout that ends with status error or without a result (OVRTX / malloc crashes:
random, at scene rebuild, the same seed passes on a rerun) is rerun up to --attempts times in a new process; the failed
attempts stay in DIR/attempt_K. DIR/policy_result.json (written only for a finished rollout): success, stop_reason (the
runner's end_reason: success_held / budget / fallen), wall_s, peak GPU memory of the rollout's processes, the paths.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HB_MODELS_H2 = os.environ.get('HB_MODELS_H2', str(ROOT / 'data/hb_models/h2_eval'))  # the H2 support files (action-stat originals); not distributed yet (MISSING.md)
GEN = {'bottle': 'h2_policy_generalization_bottle.py', 'pour': 'h2_policy_generalization_eval.py'}


def resolve(name):
    import yaml
    policy, _, ckpt = name.partition('/')
    cfg = yaml.safe_load((ROOT / 'evaluation/policy' / policy / 'deploy.yml').read_text())
    entry = cfg['checkpoints'][ckpt or cfg['default_checkpoint']]
    return entry if isinstance(entry, dict) else dict(path=entry)


def descendants(pid):
    kids, frontier = set(), {pid}
    children = {}
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                ppid = int((p / 'stat').read_text().rsplit(')', 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(p.name))
    while frontier:
        nxt = set()
        for q in frontier:
            for c in children.get(q, []):
                if c not in kids:
                    kids.add(c)
                    nxt.add(c)
        frontier = nxt
    return kids | {pid}


def gpu_mb(pids):
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    per_pid = {}  # nvidia-smi lists a process with a graphics and a compute context twice (same memory): count it once
    for line in out.strip().splitlines():
        try:
            pid, mb = (int(v) for v in line.split(','))
        except ValueError:
            continue
        if pid in pids:
            per_pid[pid] = max(per_pid.get(pid, 0), mb)
    return sum(per_pid.values())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--suite', choices=('plain', 'gen'), required=True)
    p.add_argument('--task', choices=tuple(GEN), required=True)
    p.add_argument('--policy', required=True)
    p.add_argument('--seed', type=int, required=True, help='plain: episode index 0-49; gen: trial 0-299')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--first-history', choices=('zeros', 'state'), default='zeros')
    p.add_argument('--attempts', type=int, default=3)
    p.add_argument('--log-inputs', action='store_true',  # HB-H2-DIAGLOG-20261128
                   help='diagnosis: the adapter saves every query (state, history, images, output) to DIR/model_inputs')
    p.add_argument('--task-text', help='ignored (the runner has the task prompt; the checkpoint must match it)')
    a = p.parse_args()
    entry = resolve(a.policy)
    if entry.get('h2_task') != a.task:
        raise SystemExit(f"{a.policy} is registered for task {entry.get('h2_task')!r}, not {a.task!r}")
    checkpoint, dataset, model = Path(entry['path']), Path(entry['h2_dataset']), entry['h2_model']
    if not (ROOT / dataset).is_dir() and not dataset.is_dir():
        raise SystemExit(f'dataset {dataset} missing')
    dataset = dataset if dataset.is_absolute() else ROOT / dataset
    card = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HB_MODELS=HB_MODELS_H2, PYTHONPATH=f'{ROOT}/src:{ROOT}/evaluation/runners', PXR_WORK_THREAD_LIMIT='1')
    env.pop('HB_POLICY_SERVER_DIR', None)
    if a.log_inputs:
        env['HB_H2_LOG_DIR'] = str(out / 'model_inputs')
    script = ROOT / 'evaluation/runners' / ('h2_sharpa_cropped_eval.py' if a.suite == 'plain' else GEN[a.task])
    common = ['--dataset', str(dataset), '--model', model, '--checkpoint', str(checkpoint), '--start', str(a.seed),
              '--episodes', str(a.seed + 1), '--gpu', card, '--no-demo', '--first-history', a.first_history]
    if entry.get('execution'):  # control-rate execution switch (evaluation/control_rate.py), recorded in run.json
        if entry['execution'] not in ('frame_rate', 'control_rate'):
            raise SystemExit(f"{a.policy}: execution {entry['execution']!r}, expected frame_rate or control_rate")
        common += ['--adapter-option', 'execution=' + json.dumps(entry['execution'])]
    attempts = []
    started = time.time()
    for k in range(1, a.attempts + 1):
        run = out / 'run'
        if run.exists():
            shutil.move(str(run), str(out / f'attempt_{k - 1}'))
        cmd = [sys.executable, str(script)] + (['--task', a.task, '--mode', 'random'] if a.suite == 'plain' else
                                               ['--runner', 'cropped']) + common + ['--out', str(run)]
        t0, peak = time.time(), 0
        with open(out / f'runner_attempt{k}.log', 'w') as log:
            log.write(' '.join(cmd) + '\n')
            log.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            while proc.poll() is None:
                mb = gpu_mb(descendants(proc.pid))
                peak = max(peak, mb or 0)
                time.sleep(3)
        ep = run / f'episode_{a.seed:03d}'
        row = json.loads((ep / 'result.json').read_text()) if (ep / 'result.json').exists() else None
        attempts.append(dict(attempt=k, exit=proc.returncode, wall_s=round(time.time() - t0, 1), peak_gpu_mb=peak,
                             status=row.get('status') if row else None, error=(row or {}).get('error')))
        print(json.dumps(attempts[-1]), flush=True)
        if row and row.get('status') == 'done':
            o = row['outcome']
            trial = json.loads((ep / 'trial.json').read_text()) if (ep / 'trial.json').exists() else None
            result = dict(success=bool(o['success']), success_no_2cm=bool(o.get('success_no_2cm', o['success'])),
                          stop_reason=row['end_reason'], suite=a.suite, task=a.task, policy=a.policy, seed=a.seed,
                          first_history=a.first_history, checkpoint=str(checkpoint), dataset=str(dataset),
                          execution=row.get('execution', 'frame_rate'), execution_detail=row.get('execution_detail'),
                          sim_time_s=row.get('sim_time_s'), policy_frames=row.get('policy_frames'),
                          queries=row.get('queries'), layout_seed=row.get('layout_seed'), policy_seed=row.get('policy_seed'),
                          trial=trial, outcome=o, failed_checks=[c for c, v in o.get('checks', {}).items() if not v],
                          wall_s=dict(ended=round(time.time() - started, 1), rollout=row.get('wall_s'),
                                      render=row.get('render_s'), infer=row.get('infer_s'),
                                      renderer_start=row.get('renderer_start_s')),
                          peak_gpu_mb=peak, attempts=attempts, grey_frames=[], episode=str(ep.relative_to(out)),
                          runner=' '.join(cmd))
            (out / 'policy_result.json').write_text(json.dumps(result, indent=1, default=str) + '\n')
            print(f"[queue-h2] {a.policy} {a.suite} {a.seed}: success {result['success']} stop {result['stop_reason']} "
                  f"wall {result['wall_s']['ended']} s peak GPU {peak} MB", flush=True)
            return 0
    (out / 'h2_attempts.json').write_text(json.dumps(attempts, indent=1) + '\n')
    print(f'[queue-h2] {a.policy} {a.suite} {a.seed}: no finished rollout in {a.attempts} attempts', flush=True)
    return 1


if __name__ == '__main__':
    sys.exit(main())
