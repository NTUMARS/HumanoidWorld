"""Parallel closed-loop policy evaluation: step 2 of the speed-up standard (evaluation/README.md#fast-evaluation).

One queue for every task runner (evaluation/runners/<task>_policy_eval.py; b6, b7 and c6 each had a copy of this as a shell
script). Per policy, in the order of the runs file: ONE persistent policy server (policy_client.py --serve-dir: the
model loaded once, in its own interpreter) shared by --workers rollouts at a time; each rollout is the --runner command
in its own `bwrap --unshare-net` (a private loopback for SONIC's DDS) with HB_POLICY_SERVER_DIR set, so PolicyClient
connects to the shared server instead of loading the model again. Each request still seeds its own sampling
(serve_policy.py: one get_action at a time), so a rollout does not depend on the sharing.

Runs file (--runs, default <out>/runs.txt): one rollout per line, "<policy> <seed> <name>" ('#' comments); <name> is
the rollout's folder under --out (may contain '/'). Each invocation owns a private temporary directory.
Completed rollouts are skipped. Incomplete attempts produce a .failed marker and are eligible for retry.
Claims under <out>/claims/ let queues share a runs file. Dry runs print commands without disk writes.

Split pair: with HB_SERVER_GPUS=<card> and HB_ROLLOUT_GPUS=<card> the policy server and the rollouts each
see only their own card (CUDA_VISIBLE_DEVICES stays the pair, for bookkeeping); the GPU gate checks the rollout card.
HB_ROLLOUT_GPUS may list several cards: worker k runs on the (k-1)-th modulo the list, so HB_ROLLOUT_GPUS=a,b with the
server on a puts one rollout on each card of the pair (the FastWAM_HB server is light: its card sat at 0 % while two
rollouts held the other at 100 %).
Without the split the live renderer also used the server card: under FastWAM_HB (server card busy) renders took
3-30x longer, and the gate, reading the server card, held the second worker back.

Gates before each rollout starts (a shared machine: two rollouts beside 58 GB of CPU screening ran the 125 GB
host out of memory): --min-free-gpu-mb free on the GPU (OVRTX renders grey, splat-less frames under memory pressure),
--min-avail-ram-gb MemAvailable (a b6 rollout peaks near 12 GB, a b7 one near 25 GB), --min-free-disk-gb on /, no
real-robot controller running (humanoid_newton.cli.hb.real_robot_block). Workers start --stagger-s apart. Before the
first policy the queue waits for an empty GPU (--wait-empty-mb; 0 = do not wait).

    PYTHONPATH=src:evaluation setsid nohup .venv_sim/bin/python evaluation/eval_queue.py --out <run dir> \\
        --runner 'evaluation/runners/b6_policy_eval.py --protocol v5_ready_start --policy {policy} --seed {seed} \\
                  --task-text {task} --output {output}' \\
        --task 'Pick up the chip barrel from the cart, walk to the pedal bin, step on its pedal and drop it in.' \\
        >> <run dir>/queue.log 2>&1 < /dev/null &
--runner placeholders: {policy} {seed} {name} {output} (the rollout's work folder) {task}; values are shell-quoted.
--task-for PREFIX=TEXT gives policies whose name starts with PREFIX their own instruction (e.g. B6ImageWAM/=<caption>).
Stop it by its process group (kill -TERM -- -<pgid>): the servers and rollouts are their own groups and are stopped
with it. Progress: <out>/queue_state.txt; rollout logs: <out>/logs/.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import tempfile
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO/(os.environ.get('HB_PYTHON') or '.venv_sim/bin/python')
PY_PATH = '.:src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation'
STOP = threading.Event()
CHILDREN = set()  # process groups to stop with the queue
LOCK = threading.Lock()


NETNS = REPO / 'evaluation/netns.sh'  # unshare-based private loopback, where bwrap is not installed


def rollout_wrapper():
    """The command prefix a rollout runs under: $HB_ROLLOUT_WRAPPER when set (split on spaces), else
    `bwrap --unshare-net` where bwrap is installed, else evaluation/netns.sh (unshare); each gives the rollout a
    private loopback for SONIC's DDS."""
    if os.environ.get('HB_ROLLOUT_WRAPPER'):
        return shlex.split(os.environ['HB_ROLLOUT_WRAPPER'])
    if shutil.which('bwrap'):
        return ['bwrap', '--dev-bind', '/', '/', '--unshare-net', '--']
    return [str(NETNS)]


def say(state, text):
    line = f'{datetime.now():%m-%d %H:%M:%S} {text}'
    print(line, flush=True)
    if state is None:
        return
    with LOCK, open(state, 'a') as stream:
        stream.write(line + '\n')


def free_gpu_mb(gpu=None):
    # gpu: a worker's own card (HB_ROLLOUT_GPUS); else the queue's first card
    gpu = gpu or (os.environ.get('HB_ROLLOUT_GPUS') or os.environ.get('CUDA_VISIBLE_DEVICES', '0')).split(',')[0] or '0'
    out = subprocess.run(['nvidia-smi', '-i', gpu, '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout.splitlines()[0]
    total, used = (int(v) for v in out.split(','))
    return total - used


def ram_gb(field):
    with open('/proc/meminfo') as meminfo:
        for line in meminfo:
            if line.startswith(field + ':'):
                return int(line.split()[1]) / 1048576
    return 0.


def avail_ram_gb():
    return ram_gb('MemAvailable')


def real_robot_running():
    try:
        if str(REPO/'src') not in sys.path:
            sys.path.insert(0, str(REPO/'src'))
        from humanoid_newton.cli.hb import real_robot_block
        return real_robot_block('eval_queue')
    except ImportError:  # outside the simulation environment: no check (said once at start)
        return False


def read_runs(path, rows=None):
    if rows is None:
        rows = Path(path).read_text().splitlines()
    if not isinstance(rows, list) or not all(isinstance(row, str) for row in rows):
        raise SystemExit('expected an array of run lines')
    runs = []
    for number, line in enumerate(rows, 1):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3 or not parts[1].lstrip('-').isdigit():
            raise SystemExit(f'{path}:{number}: expected "<policy> <seed> <name>", got {line!r}')
        name = Path(parts[2])
        if (name.anchor or not name.parts or '..' in name.parts or name.as_posix() != parts[2]
                or name.parts[0] in {'logs', 'claims', 'queue_state.txt', 'runs.txt'}):
            raise SystemExit(f'{path}:{number}: invalid rollout name {parts[2]!r}')
        runs.append(dict(policy=parts[0], seed=int(parts[1]), name=parts[2]))
    names = [r['name'] for r in runs]
    if len(set(names)) != len(names):
        raise SystemExit(f'{path}: a rollout name twice')
    paths = set(map(Path, names))
    if any(set(path.parents) & paths or path.name.endswith(('.failed', '.failed_dir')) for path in paths):
        raise SystemExit(f'{path}: overlapping rollout output or failure marker paths')
    if len({name.replace('/', '_') for name in names}) != len(names):
        raise SystemExit(f'{path}: rollout names collide after flattening')
    if not runs:
        raise SystemExit(f'{path}: no rollouts')
    return runs


def result_at(directory):
    try:
        record = json.loads((directory/'policy_result.json').read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def completed(record):
    # Legacy runners omit status. A completed negative verdict is still a valid rollout.
    return (record.get('status') in (None, 'completed') and isinstance(record.get('success'), bool)
            and not any(record.get(k) for k in ('invalid', 'error', 'infrastructure_error',
                                                'finalization_error', 'grey_frames'))
            and record.get('evaluation_started') is not False
            and not str(record.get('stop_reason', '')).lower().startswith('error:'))


def short_temp():
    parent = Path(tempfile.gettempdir()).absolute()
    return parent if len(os.fsencode(parent)) <= 55 else Path('/tmp')


class Queue:
    def __init__(self, a):
        self.a = a
        self.out = a.out.resolve()
        rows = getattr(a, 'runs_json', None)
        self.runs = read_runs(a.runs or self.out/'runs.txt', rows)
        self.claims, self.logs = self.out/'claims', self.out/'logs'
        self.state = None if a.dry_run else self.out/'queue_state.txt'
        self.tasks = [tuple(item.split('=', 1)) for item in a.task_for]
        self.failed = threading.Event()
        self.by_policy = {}
        for run in self.runs:
            self.by_policy.setdefault(run['policy'], []).append(run)
        self.pending = deque()
        self.process = None
        self.work = None

    def task(self, policy):
        return next((text for prefix, text in self.tasks if policy.startswith(prefix)), self.a.task)

    def finished(self, name):
        result = result_at(self.out/name)
        if not completed(result):
            return False
        return True

    def flat(self, name):
        return name.replace('/', '_')

    @staticmethod
    def card(worker):
        """HB_ROLLOUT_GPUS=a,b,...: worker k (1-based) runs on card k-1 modulo the list else None."""
        cards = [c for c in os.environ.get('HB_ROLLOUT_GPUS', '').split(',') if c]
        return cards[(worker - 1) % len(cards)] if cards else None

    def gates(self, card=None):
        """Wait until a rollout may start; False when the queue must stop."""
        if self.a.dry_run:
            return True
        while not STOP.is_set():
            if self.process is not None and self.process.poll() is not None:
                say(self.state, 'STOP: policy server exited')
                return False
            if shutil.disk_usage('/').free / 1e9 < self.a.min_free_disk_gb:
                say(self.state, f'STOP: free disk on / below {self.a.min_free_disk_gb} GB')
                return False
            if real_robot_running():
                say(self.state, 'STOP: a real-robot controller runs on this machine')
                return False
            if free_gpu_mb(card) >= self.a.min_free_gpu_mb and avail_ram_gb() >= self.a.min_avail_ram_gb:
                return True
            STOP.wait(15)
        return False

    def command(self, run, output):
        values = dict(policy=run['policy'], seed=str(run['seed']), name=run['name'], output=str(output),
                      task=self.task(run['policy']))
        args = shlex.split(self.a.runner.format(**{k: shlex.quote(v) for k, v in values.items()}))
        return [*rollout_wrapper(), str(PYTHON), *args]

    def environment(self, server_dir, card=None):
        env = dict(os.environ, PYTHONPATH=PY_PATH, PXR_WORK_THREAD_LIMIT='1')
        if card is not None:  # split pair: a rollout (sim, SONIC, live renderer) sees only its worker's card
            env['CUDA_VISIBLE_DEVICES'] = card
        if server_dir is not None:
            env['HB_POLICY_SERVER_DIR'] = str(server_dir)
        return env

    @contextmanager
    def claim(self, run):
        """Hold this claim only for the duration of the attempt, including publication."""
        if self.a.dry_run:
            yield True
            return
        name = run['name']
        claim = self.claims/self.flat(name)
        try:
            claim.mkdir()
        except FileExistsError:
            # A peer may have published since we built the pending queue.
            if not self.finished(name):
                say(self.state, f'{name}: already claimed, check {claim} if no queue is active')
                self.failed.set()
            yield False
            return
        try:
            yield not self.finished(name)
        finally:
            claim.rmdir()

    def publish(self, run, work, code):
        """Publish a complete tree atomically. Keep retry diagnostics out of score collection."""
        name = run['name']
        target = self.out/name
        target.parent.mkdir(parents=True, exist_ok=True)
        marker = target.with_name(target.name + '.failed')
        result = result_at(work)
        preview = bool(os.environ.get('HB_PREVIEW_FIRST_FRAME'))
        if preview:
            valid = (code == 0 and all((work/f'preview_{camera}.png').is_file()
                                       for camera in ('ego_view', 'chest')))
        else:
            valid = code == 0 and completed(result)
        # Incomplete records must not look like scored failures to summary readers.
        if (preview or not valid) and (work/'policy_result.json').is_file():
            (work/'policy_result.json').rename(work/('preview_result.json' if preview else 'incomplete_result.json'))
        destination = target if valid else target.with_name(target.name + '.failed_dir')
        if work.is_dir():
            with tempfile.TemporaryDirectory(prefix='.hb-stage-', dir=target.parent) as stage:
                partial = Path(stage)/'attempt'
                shutil.copytree(work, partial, symlinks=False)
                if destination.exists():
                    if destination.is_symlink() or not destination.is_dir():
                        raise FileExistsError(f'refusing to replace {destination}')
                    if valid and not ((target/'policy_result.json').is_file() or (target/'preview_ego_view.png').is_file()):
                        raise FileExistsError(f'unknown output directory: {target}')
                    previous = Path(tempfile.mkdtemp(prefix='.hb-retry-', dir=target.parent))
                    destination.rename(previous/'attempt')
                partial.rename(destination)
            shutil.rmtree(work)
        if valid:
            marker.unlink(missing_ok=True)
            if preview:
                say(self.state, f'{name}: preview ready, head and chest images saved (unscored)')
            else:
                say(self.state, f"{name}: exit {code}, success {result.get('success')}, stop {result.get('stop_reason')}")
        else:
            marker.write_text(f'exit {code}\n')
            self.failed.set()
            say(self.state, f'{name}: FAILED exit {code}, no valid completion (logs/{self.flat(name)}.log)')

    @contextmanager
    def rollout_env(self, server_dir, worker):
        env = self.environment(server_dir, self.card(worker))
        # A plain env wrapper explicitly opts into a shared simulation host.
        # Every queue worker owns its domain. Stale shell settings must not cause cross-talk.
        if os.environ.get('HB_ROLLOUT_WRAPPER') == 'env':
            if str(REPO) not in sys.path:
                sys.path.insert(0, str(REPO))
            from evaluation.task_dr.dr_fast import lease_domain
            from evaluation.controller_network import shared_environment
            domain, lease = lease_domain(130 + worker)
            with lease:
                yield shared_environment(env, domain)
        else:
            yield env

    def rollout(self, run, server_dir, worker):
        flat = self.flat(run['name'])
        work = self.work/flat
        say(self.state, f"{run['name']}: start w{worker} ({run['policy']}, seed {run['seed']})")
        command = self.command(run, work)
        if self.a.dry_run:
            say(None, '  ' + shlex.join(command))
            return
        path = self.logs/f'{flat}.log'
        if path.is_symlink():
            raise FileExistsError(f'refusing to replace {path}')
        if path.is_file():
            path.rename(self.logs/f'{flat}.{self.work.name}.previous.log')
        with path.open('x') as log, self.rollout_env(server_dir, worker) as env:
            process = subprocess.Popen(command, cwd=REPO, env=env,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            CHILDREN.add(process.pid)
            try:
                code = process.wait()
            finally:
                CHILDREN.discard(process.pid)
        self.publish(run, work, code)

    def worker(self, policy, server_dir, number):
        while not STOP.is_set():
            with LOCK:
                if not self.pending:
                    return
                run = self.pending.popleft()
            try:
                with self.claim(run) as acquired:
                    if not acquired:
                        continue
                    if not self.gates(self.card(number)):
                        self.failed.set()
                        return
                    self.rollout(run, server_dir, number)
            except Exception as error:
                self.failed.set()
                say(self.state, f"{run['name']}: FAILED {type(error).__name__}: {error}")

    @contextmanager
    def server(self, policy):
        """Own this server's IPC and process group through startup, execution and cleanup."""
        ipc = (nullcontext(self.work/'server') if self.a.dry_run else
               tempfile.TemporaryDirectory(prefix='hbq-', dir=short_temp()))
        with ipc as folder:
            directory = Path(folder)
            command = [str(PYTHON), 'evaluation/policy_client.py', '--serve-dir', str(directory),
                       '--policy', policy, '--task', self.task(policy), '--device', self.a.device]
            if self.a.dry_run:
                say(None, '  ' + shlex.join(command))
                yield directory
                return
            path = self.logs/f"server_{self.flat(policy)}.{directory.name}.log"
            env = dict(os.environ, PYTHONPATH='evaluation')
            if os.environ.get('HB_SERVER_GPUS'):
                env['CUDA_VISIBLE_DEVICES'] = os.environ['HB_SERVER_GPUS']
            with path.open('x') as log:
                process = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            CHILDREN.add(process.pid)
            self.process = process
            try:
                deadline = time.monotonic() + self.a.server_timeout_s
                report = directory/'policy_server.json'
                while not STOP.is_set() and process.poll() is None:
                    if report.exists() and (directory/'policy.sock').exists():
                        load = json.loads(report.read_text()).get('load_seconds')
                        say(self.state, f'{policy}: shared server ready (load {load} s, log {path})')
                        yield directory
                        if process.poll() is not None:
                            raise RuntimeError(f'{policy} server exited unexpectedly, see {path}')
                        return
                    if time.monotonic() >= deadline:
                        break
                    STOP.wait(1)
                raise RuntimeError(f'{policy} server did not start, see {path}')
            finally:
                stop_group(process)
                self.process = None

    def run(self):
        if self.a.dry_run:
            self.work = Path(self.a.work or os.environ.get('TMPDIR') or '/tmp')/'hbq-dry-run'
            return self.schedule()
        self.claims.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        parent = self.a.work.resolve() if self.a.work else short_temp()
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='hbq-', dir=parent) as folder:
            self.work = Path(folder)
            return self.schedule()

    def schedule(self):
        say(self.state, f"eval_queue start: {len(self.runs)} rollouts, workers {self.a.workers}, "
                        f"gates GPU {self.a.min_free_gpu_mb} MB / RAM {self.a.min_avail_ram_gb} GB")
        wait = self.a.wait_empty_mb and not self.a.dry_run
        for policy, runs in self.by_policy.items():
            self.pending = deque(r for r in runs if not self.finished(r['name']))
            if not self.pending or STOP.is_set():
                continue
            if wait:
                quiet = 0
                while quiet < 2 and not STOP.is_set():
                    quiet = quiet + 1 if free_gpu_mb() >= self.a.wait_empty_mb else 0
                    if quiet < 2:
                        STOP.wait(20)
                if STOP.is_set():
                    break
                wait = False
            try:
                with self.server(policy) as directory:
                    count = min(self.a.workers, len(self.pending))
                    with ThreadPoolExecutor(max_workers=count) as pool:
                        futures = []
                        for number in range(1, count + 1):
                            if number > 1 and not self.a.dry_run and STOP.wait(self.a.stagger_s):
                                break
                            futures.append(pool.submit(self.worker, policy, directory, number))
                        for future in futures:
                            future.result()
            except Exception as error:
                self.failed.set()
                say(self.state, f'FAILED: {policy}: {type(error).__name__}: {error}')
        failed = self.failed.is_set() or STOP.is_set()
        say(self.state, 'QUEUE_FAILED' if failed else 'QUEUE_DONE')
        return int(failed)


def stop_group(process, timeout=10.):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            continue
    CHILDREN.discard(process.pid)


def on_signal(number, frame):
    STOP.set()
    for pgid in list(CHILDREN):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True, help='the evaluation folder (git-ignored); runs.txt by default')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--runs-json', type=json.loads, help='inline JSON array of run lines')
    source.add_argument('--runs', type=Path, help='runs file (default <out>/runs.txt)')
    p.add_argument('--runner', required=True, help='rollout command after the python interpreter, with placeholders')
    p.add_argument('--task', required=True, help='instruction passed to the server and {task}')
    p.add_argument('--task-for', action='append', default=[], metavar='PREFIX=TEXT')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--min-free-gpu-mb', type=int, default=9000)
    p.add_argument('--min-avail-ram-gb', type=float, default=32.)
    p.add_argument('--min-free-disk-gb', type=float, default=1.5)
    p.add_argument('--stagger-s', type=float, default=60.)
    p.add_argument('--wait-empty-mb', type=int, default=28000, help='free GPU memory the queue waits for first (0: no)')
    p.add_argument('--server-timeout-s', type=float, default=900.)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--work', type=Path, help='parent for a private rollout work directory (default system temp)')
    p.add_argument('--dry-run', action='store_true', help='print the server and rollout commands, run nothing')
    a = p.parse_args()
    if a.workers < 1:
        p.error('--workers must be positive')
    if not a.dry_run and ram_gb('MemTotal') < a.min_avail_ram_gb:
        p.error(f'Host RAM is below the required {a.min_avail_ram_gb:g} GiB of available memory')
    for item in a.task_for:
        if '=' not in item:
            p.error(f'--task-for {item!r}: expected PREFIX=TEXT')
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    return Queue(a).run()


if __name__ == '__main__':
    raise SystemExit(main())
