"""Run one category of a task suite (evaluation/<suite>/jobs/<category>_350.json) for one or more policies.

    python evaluation/task_dr/dr_fast.py --suite a29_drawer --category plain --models ACT/a29_b512_s4000
    python evaluation/task_dr/dr_fast.py --suite b17_tray --category A --models <Policy>/<checkpoint>,... --workers 4

The fast path of evaluation/a10_dr/dr_fast.py for any registered task: the model is loaded ONCE into a persistent
policy server (evaluation/policy_client.py --serve-dir) and every rollout (evaluation/runners/task_policy_eval.py)
connects through HB_POLICY_SERVER_DIR. A rollout has its own scene, controller, renderer, DDS domain and sampling
seed. Completed rollouts are skipped, so re-running the same command re-runs only the invalid ones
(infrastructure errors are never failures).

--models takes registered policies (evaluation/policy/<Policy>/deploy.yml checkpoints) or keys of the suite's
optional models.json ({"key": "<Policy>/<checkpoint>"}); the output folder is the key (or the name with / -> _).
Environment: HB_DR_OUT (output root; policy sockets live in private temporary directories),
HB_DR_GPUS (default 0; one rollout per listed entry), HB_DR_DOMAIN_BASE (default 130, domains stay in
[100, 180)), HB_DR_CPUS_PER_WORKER (pin each worker to that many cores), HB_DR_TIMEOUT_S (wall limit of a rollout,
default 2400), SONIC_CUDA_COMPAT_DIR, HB_PYTHON, HB_REPO.
"""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
REPO = Path(os.environ.get('HB_REPO', Path(__file__).resolve().parents[2]))
PYTHON = os.environ.get('HB_PYTHON', sys.executable)
RUNNER = REPO/'evaluation/runners/task_policy_eval.py'
LOCK = threading.Lock()
LIB = ':'.join([*[d for d in [os.environ.get('SONIC_CUDA_COMPAT_DIR') or '/usr/local/cuda-13.0/compat']
                  if Path(d).is_dir()],  # CUDA forward compatibility, where the driver needs it
                str(REPO/'whole_body_controller/runtime/lib'),
                str(REPO/'whole_body_controller/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64'),
                *filter(None, os.environ.get('LD_LIBRARY_PATH', '').split(':'))])


def log(**kw):
    with LOCK:
        print(json.dumps(kw), flush=True)


def _stop_group(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


@contextmanager
def policy_server(key, policy, task, gpu, servers):
    """One private IPC directory per server. Keep its log in the configured results tree."""
    servers.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.gettempdir()).absolute()
    # A long TMPDIR must not reintroduce the Linux sockaddr_un limit.
    if len(os.fsencode(parent/'hbdr-XXXXXXXX'/'policy.sock')) >= 108:
        parent = Path('/tmp')
    with tempfile.TemporaryDirectory(prefix='hbdr-', dir=parent) as directory:
        serve_dir = Path(directory)
        server_log = servers/f'{key}.{serve_dir.name}.log'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), LD_LIBRARY_PATH=LIB)
        command = [PYTHON, str(REPO/'evaluation/policy_client.py'), '--serve-dir', str(serve_dir),
                   '--policy', policy, '--task', task, '--device', 'cuda:0']
        with server_log.open('x') as handle:
            proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + int(os.environ.get('HB_DR_SERVER_WAIT_S', '1200'))
            while proc.poll() is None:
                if (serve_dir/'policy.sock').exists() and (serve_dir/'policy_server.json').exists():
                    log(event='server_ready', model=key, gpu=gpu, dir=str(serve_dir), server_log=str(server_log))
                    yield serve_dir
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'policy server for {key} did not become ready: see {server_log}')
                time.sleep(1)
            raise RuntimeError(f'policy server for {key} exited: see {server_log}')
        finally:
            _stop_group(proc)


def run_workers(model, jobs, workers, run):
    """Finish independent jobs, reporting infrastructure errors to the invoking shell."""
    queue = iter(jobs)

    def worker(index):
        failed = 0
        while True:
            with LOCK:
                job = next(queue, None)
            if job is None:
                return failed
            try:
                run(job, index)
            except Exception as error:
                failed += 1
                log(event='error', model=model, job=job[0], error=f'{type(error).__name__}: {error}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(worker, range(workers)))


@contextmanager
def claim_rollout(out):
    """Serialize retries before checking completion or removing an incomplete output."""
    import fcntl
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent/f'.{out.name}.lock').open('a') as claim:
        fcntl.flock(claim, fcntl.LOCK_EX)
        yield


def launch_rollout(command, env, lease, logfile, timeout):
    with lease, logfile.open('w') as handle:
        proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                _stop_group(proc)
            raise TimeoutError(f'rollout exceeded {timeout}s: see {logfile}') from error


def check_rollout(out, result, code):
    if os.environ.get('HB_PREVIEW_FIRST_FRAME'):
        if (code == 0 and result.get('status') == 'preview' and not result.get('finalization_error')
                and all((out/f'preview_{camera}.png').is_file() for camera in ('ego_view', 'chest'))):
            return
    elif code == 0 and result.get('status') == 'completed':
        return
    raise RuntimeError(f"rollout exit {code}, status {result.get('status')!r}: see {out}.log")


def lease_domain(preferred):
    """Reserve a controller domain in [100, 180) until the caller closes the lease."""
    from evaluation.controller_network import reserve_controller
    shared = os.environ.get('HB_ROLLOUT_WRAPPER', 'env') == 'env'
    for domain in [preferred] + [d for d in range(100, 180) if d != preferred]:
        if not 100 <= domain < 180:
            continue
        lease = reserve_controller(domain, check_host=shared)
        if lease is not None:
            return domain, lease
    raise RuntimeError('No free G1 controller domains or port pairs. Retry after a worker exits.')


def run_one(out_root, key, policy, serve_dir, job, worker, budget_s):
    name, seed, config, conditions = job
    out = out_root/key/name
    with claim_rollout(out):
        done = out / ('preview_result.json' if os.environ.get('HB_PREVIEW_FIRST_FRAME') else 'policy_result.json')
        if done.exists():
            try:
                if json.loads(done.read_text()).get('status') == 'completed':
                    return
            except ValueError:
                pass
        if out.exists():
            shutil.rmtree(out)
        gpus = tuple(int(g) for g in os.environ.get('HB_DR_GPUS', '0').split(','))
        gpu = gpus[worker % len(gpus)]
        domain, lease = lease_domain(int(os.environ.get('HB_DR_DOMAIN_BASE', '130')) + worker)
        env = os.environ.copy()
        env.update(HB_POLICY_SERVER_DIR=str(serve_dir), CUDA_VISIBLE_DEVICES=str(gpu), SONIC_DDS_DOMAIN=str(domain),
                   SONIC_ZMQ_PORT=str(5556 + 2*domain), SONIC_ZMQ_OUT_PORT=str(5557 + 2*domain), OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PXR_WORK_THREAD_LIMIT='1', NO_ALBUMENTATIONS_UPDATE='1',
                   LD_LIBRARY_PATH=LIB)
        command = [PYTHON, '-u', str(RUNNER), '--policy', policy, '--task-config', str(config), '--seed', str(seed),
                   '--output', str(out), '--render-gpu', str(gpu)]
        if conditions:
            command += ['--eval-conditions', str(conditions)]
        if budget_s is not None:
            command += ['--budget-s', str(budget_s)]
        per = int(os.environ.get('HB_DR_CPUS_PER_WORKER', '0'))
        if per > 0:
            command = ['taskset', '-c', f'{worker*per}-{worker*per + per - 1}'] + command
        began, limit = time.monotonic(), float(os.environ.get('HB_DR_TIMEOUT_S', '2400'))
        code = launch_rollout(command, env, lease, out.parent/f'{name}.log', limit)
        result = json.loads(done.read_text()) if done.is_file() else {}
        log(event='done', model=key, name=name, seed=seed, status=result.get('status'), success=result.get('success'),
            seconds=round(time.monotonic() - began, 1))
        check_rollout(out, result, code)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--suite', required=True, help='suite folder under evaluation/ (b17_tray, a5_box_trolley)')
    p.add_argument('--category', required=True, help='plain, A, B, C, D (E where the suite has it)')
    p.add_argument('--models', required=True, help='comma-separated policies or models.json keys')
    p.add_argument('--jobs-file', type=Path, default=None, help='default: evaluation/<suite>/jobs/<category>_350.json')
    p.add_argument('--limit', type=int, default=None, help='only the first N jobs (smoke)')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--server-gpu', type=int, default=0)
    p.add_argument('--budget-s', type=float, default=None, help='policy seconds; default: the task time limit')
    args = p.parse_args()
    suite = REPO/'evaluation'/args.suite
    jobs_file = (args.jobs_file or suite/'jobs'/f'{args.category}_350.json').resolve()
    base = jobs_file.parent
    jobs = [(row[0], int(row[1]), (base/row[2]).resolve(), (base/row[4]).resolve() if len(row) > 4 and row[4] else None)
            for row in json.loads(jobs_file.read_text())][:args.limit]
    if not jobs or args.workers < 1:
        p.error('at least one job and one worker are required')
    aliases = json.loads((suite/'models.json').read_text()) if (suite/'models.json').exists() else {}
    out_root = Path(os.environ.get('HB_DR_OUT', REPO/'data/eval'/args.suite))
    servers = out_root/'_srv'/args.category
    task = json.loads(jobs[0][2].read_text())['instruction']
    log(event='plan', suite=args.suite, category=args.category, models=args.models, jobs=len(jobs), out=str(out_root))
    failed = 0
    for model in args.models.split(','):
        policy, key = aliases.get(model, model), model.replace('/', '_')
        with policy_server(key, policy, task, args.server_gpu, servers) as serve_dir:
            def run(job, worker):
                run_one(out_root/args.category, key, policy, serve_dir, job, worker, args.budget_s)
            failed += run_workers(key, jobs, args.workers, run)
        log(event='model_complete', model=key, category=args.category)
    log(event='complete', category=args.category, errors=failed)
    return int(failed > 0)


if __name__ == '__main__':
    raise SystemExit(main())
