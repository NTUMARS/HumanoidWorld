"""Benchmark v2 entry point (RoboDojo ``scripts/robodojo.sh`` style); run it as ``bash scripts/hb.sh <command>``.

CPU commands: ``doctor`` (environment and machine), ``tasks`` (id, scene, instruction), ``check <task>`` (one task
without a GPU), ``export`` and ``summarize``. GPU commands: ``smoke <task>`` (one episode: setup, reset, expert,
reward), ``collect`` and ``render``. ``collect``, ``render``, ``export`` and ``summarize`` belong to
``humanoid_newton.collect.cli``. ``smoke`` and ``collect`` append one row per rollout to
``evaluation/runners/task_data/<task>/rollouts.md`` (``collect/rollouts.py``). ``scripts/hb.sh`` sets the interpreter and ``PYTHONPATH``
and runs ``smoke`` and ``collect`` in a private network namespace, or with a reserved DDS domain and ZMQ ports on the
host loopback where no namespace is available (``env/robot.py::controller_endpoint``). GPU commands
do not start while a real-robot job runs on this machine (no SONIC or GPU-heavy job while the
real controller runs on enp4s0); they exit with ``EXIT_REAL_ROBOT`` so a caller can retry later.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from humanoid_newton.env.registry import Check
from humanoid_newton.runtime.project_catalog import REPO_ROOT

COLLECT_COMMANDS = ('collect', 'render', 'export', 'summarize')
GPU_COMMANDS = ('smoke', 'collect', 'render')
EXIT_REAL_ROBOT = 75  # sysexits EX_TEMPFAIL: try again once the real-robot job has stopped
REAL_ROBOT_INTERFACE = 'enp4s0'
WBC = 'whole_body_controller'
SONIC_BINARY = f'{WBC}/gear_sonic_deploy/target/release/g1_deploy_onnx_ref'
SONIC_LIBRARY_DIRS = (f'{WBC}/runtime/lib', f'{WBC}/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64')
SONIC_MODELS = (('model:sonic:v1.1', 'encoder'), ('model:sonic:v1.1', 'decoder'), ('model:sonic:v1.1', 'observations'),
                ('model:planner:v2', 'planner'), ('robot:g1', 'inspire_controller_mjcf'))
# Pinned versions; install.sh checks the controller pair.
SIM_PACKAGES = {'newton': '1.5.1', 'warp-lang': '1.16.0'}
CONTROLLER_PACKAGES = {'newton': '1.5.1', 'warp-lang': '1.17.0'}
# LeRobot loading check of exports (optional): the sibling GR00T-WholeBodyControl checkout, as on the lab workstation.
EXPORT_PYTHON = REPO_ROOT.parent / 'GR00T-WholeBodyControl/.venv_data_collection/bin/python'


def pop_gpu(argv: list[str]) -> tuple[list[str], str | None]:
    """Remove ``--gpu N`` / ``--gpu=N`` (any position) from argv; N becomes CUDA_VISIBLE_DEVICES."""
    rest, gpu, items = [], None, iter(argv)
    for item in items:
        if item == '--gpu' or item.startswith('--gpu='):
            gpu = item.split('=', 1)[1] if '=' in item else next(items, None)
            if gpu is None or not re.fullmatch(r'\d+(,\d+)*', gpu):
                raise SystemExit(f'[hb] --gpu needs a device index such as 0 or 0,1, got {gpu!r}')
        else:
            rest.append(item)
    return rest, gpu


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='bash scripts/hb.sh', description='Benchmark v2: tasks, checks, smoke '
                                     'runs and collection. Global option: --gpu N (CUDA_VISIBLE_DEVICES).')
    commands = parser.add_subparsers(dest='command', required=True, metavar='command')
    doctor = commands.add_parser('doctor', help='check interpreters, SONIC, distributed scene payloads, GPU, '
                                 'real-robot jobs and network namespaces (CPU)')
    doctor.add_argument('--scene', action='append', dest='scenes', help='Check this scene; repeat for several '
                        '(default: scenes in the HF installation manifest)')
    doctor.add_argument('--with-curobo', action='store_true', help='Require the optional cuRobo grasp planner')
    commands.add_parser('tasks', help='list v2 tasks: id, scene, instruction (CPU)')
    check = commands.add_parser('check', help='validate one task: config, scene, assets, layout, randomization, '
                                'task class (CPU)')
    check.add_argument('task')
    smoke = commands.add_parser('smoke', help='one episode on the GPU: setup, reset, expert, reward')
    smoke.add_argument('task')
    smoke.add_argument('--seed', type=int, default=0, help='episode seed (default 0)')
    smoke.add_argument('--levels', nargs='*', default=[], help='randomization levels, e.g. L3 or L1+L3 (default none)')
    smoke.add_argument('--record', action='store_true',
                       help='also record the episode (frames, states, metadata) into <output>/episode for hb-style '
                            'offline rendering (rendering/episode_render.render_episode)')
    smoke.add_argument('--output', type=Path, help='fresh run directory (default '
                       'evaluation/runners/task_data/<task>/<YYYYMMDD_HHMMSS>_smoke<seed>/)')
    for name in COLLECT_COMMANDS:
        commands.add_parser(name, add_help=False, help=f'{name} (humanoid_newton.collect.cli; options there)')
    return parser


def main(argv=None) -> int:
    argv, gpu = pop_gpu(list(sys.argv[1:] if argv is None else argv))
    if gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu  # before anything initializes CUDA
    if argv and argv[0] in COLLECT_COMMANDS:
        if argv[0] in GPU_COMMANDS and real_robot_block(argv[0]):
            return EXIT_REAL_ROBOT
        if argv[0] == 'collect':
            host_network_notice('collect')
        return delegate(argv[0], argv[1:])
    args = build_parser().parse_args(argv)
    if args.command == 'doctor':
        return run_doctor(args.scenes, require_curobo=args.with_curobo)
    if args.command == 'tasks':
        return run_tasks()
    if args.command == 'check':
        return run_check(args.task)
    return run_smoke(args.task, args.seed, args.levels, args.output, record=args.record)


def delegate(command: str, argv: list[str]) -> int:
    try:
        from humanoid_newton.collect.cli import main as collect_main
    except ModuleNotFoundError as exc:
        if exc.name not in ('humanoid_newton.collect', 'humanoid_newton.collect.cli'):
            raise
        print(f'[hb {command}] humanoid_newton.collect.cli is not available: {exc}', file=sys.stderr)
        return 2
    return int(collect_main(command, list(argv)) or 0)


def print_checks(command: str, checks: list[Check]) -> None:
    width = max((len(check.name) for check in checks), default=0)
    for check in checks:
        print(f'[hb {command}] {check.status:<4}  {check.name:<{width}}  {check.detail}')


def run_tasks() -> int:
    from humanoid_newton.env.registry import TaskConfigError, list_tasks, load_task_config
    try:
        ids = list_tasks()
    except TaskConfigError as exc:
        print(f'[hb tasks] {exc}', file=sys.stderr)
        return 1
    rows, status = [('id', 'scene', 'instruction')], 0
    for task_id in ids:
        try:
            config = load_task_config(task_id)
            rows.append((task_id, config['scene'], config['instruction']))
        except TaskConfigError as exc:
            rows.append((task_id, 'INVALID', str(exc)))
            status = 1
    widths = [max(len(row[i]) for row in rows) for i in range(2)]
    for task_id, scene, text in rows:
        print(f'{task_id:<{widths[0]}}  {scene:<{widths[1]}}  {text}')
    if not ids:
        print('[hb tasks] no v2 task in configs/tasks/*.yaml', file=sys.stderr)
    return status


def run_check(task_id: str) -> int:
    from humanoid_newton.env.registry import check_task
    checks = check_task(task_id)
    print_checks('check', checks)
    failed = sum(check.status == 'fail' for check in checks)
    warned = sum(check.status == 'warn' for check in checks)
    print(f'[hb check] {task_id}: {"FAILED" if failed else "passed"} ({failed} failed, {warned} warnings)')
    return 1 if failed else 0


def run_smoke(task_id: str, seed: int, levels: list[str], output: Path | None, *, record: bool = False) -> int:
    """setup -> reset(seed, levels) -> play_expert -> run_reward; prints and writes ``smoke_result.json`` and appends
    the rollout's row to ``evaluation/runners/task_data/<task>/rollouts.md`` (also when the run raises)."""
    from humanoid_newton.env.seed import check_seed
    from humanoid_newton.runtime.task_randomization import combination_name, parse_levels
    try:
        seed, levels = check_seed(seed), list(parse_levels(levels))
    except ValueError as exc:
        print(f'[hb smoke] {exc}', file=sys.stderr)
        return 2
    if real_robot_block('smoke'):
        return EXIT_REAL_ROBOT
    host_network_notice('smoke')
    from humanoid_newton.collect import rollouts
    from humanoid_newton.env.registry import load_task
    from humanoid_newton.env.task_env import ExpertFailure
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output = Path(output or rollouts.TASKS_DIR / task_id / f'{stamp}_smoke{seed}').resolve()
    if output.exists():
        print(f'[hb smoke] output exists, choose a fresh directory: {output}', file=sys.stderr)
        return 2
    env = load_task(task_id, dict(name='smoke', output_dir=str(output)))
    result = dict(task=task_id, seed=seed, levels=combination_name(levels), output_dir=str(output))
    command = f'hb smoke {task_id} --seed {seed}' + (f' --levels {result["levels"]}' if levels else '')

    def log(text: str) -> None:
        rollouts.append_rollout(task_id, output.name, command, f'{seed} / {result["levels"]}', text, output)

    recorder = None
    try:
        env.setup()
        env.reset(seed, levels)
        if record:  # frames, states and metadata for the offline renderer (collect's recorder, no QA)
            from humanoid_newton.collect.recorder import EpisodeRecorder
            recorder = EpisodeRecorder(output / 'episode', task_id=task_id, config_name='smoke', seed=seed,
                                       levels=levels)
            recorder.begin(env)
        try:
            env.play_expert()
            result['expert'] = 'completed'
        except ExpertFailure as exc:
            result['expert'] = f'failed: {exc}'
        finally:
            if recorder is not None:
                recorder.detach()
        reward_satisfied = bool(env.run_reward())
        result['success'] = result['expert'] == 'completed' and reward_satisfied
        result['reward'] = env.reward.summary()
        result['score'] = float(env.get_score())
        result['sim_time_s'] = float(env.scene.sim_time_s)
        result['notices'] = list(getattr(env, 'notices', []))  # reset() restarts them for each episode
        if hasattr(env, 'timing_summary'):
            result['timing'] = env.timing_summary()
        if recorder is not None:
            recorder.finish(dict(success=result['success'], stop_reason=result['expert'], notices=result['notices']))
            result['episode_dir'] = str(output / 'episode')
    except BaseException as exc:
        log(f'error: {type(exc).__name__}: {exc}'[:300])
        raise
    finally:
        env.close()
    text = json.dumps(result, indent=1, default=float)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'smoke_result.json').write_text(text + '\n')
    log(f'{"success" if result["success"] else "failure"}; expert {result["expert"]}; score {result["score"]:.0f}; '
        f'{result["sim_time_s"]:.1f} s simulated')
    print(text)
    print(f'[hb smoke] {task_id} seed {seed}: expert {result["expert"]}, success {result["success"]}, '
          f'score {result["score"]:.0f}; {output}')
    return 0 if result['success'] else 1


# real-robot guard ---------------------------------------------------------------------------------------------------

def real_robot_processes(proc: Path = Path('/proc')) -> list[dict]:
    """Real-robot jobs on this machine: SONIC deployed on the robot interface (``g1_deploy_onnx_ref ... enp4s0``)
    or the AURA robot policy server (``serve_aura_robot.py``). Shell and ``just`` wrappers around them are not
    counted; neither is this process."""
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            args = [arg for arg in (entry / 'cmdline').read_bytes().decode(errors='replace').split('\0') if arg]
        except OSError:
            continue
        if not args:
            continue
        try:
            executable = Path(os.readlink(entry / 'exe')).name.removesuffix(' (deleted)')
        except OSError:
            executable = Path(args[0]).name
        if executable == 'g1_deploy_onnx_ref' and REAL_ROBOT_INTERFACE in args[1:]:
            kind = f'SONIC on {REAL_ROBOT_INTERFACE}'
        elif executable.startswith('python') and any(Path(arg).name == 'serve_aura_robot.py' for arg in args[1:]):
            kind = 'AURA robot policy server'
        else:
            continue
        found.append(dict(pid=int(entry.name), kind=kind, command=' '.join(args)[:200]))
    return sorted(found, key=lambda item: item['pid'])


def real_robot_block(command: str) -> bool:
    """True (and says why) when a real-robot job runs: GPU commands wait for it."""
    found = real_robot_processes()
    for item in found:
        print(f'[hb {command}] real-robot job running: pid {item["pid"]} ({item["kind"]}): {item["command"]}',
              file=sys.stderr)
    if found:
        print(f'[hb {command}] not starting GPU work while it runs (docs/development.md); CPU commands (tasks, '
              f'check, export, summarize) still work. Exit {EXIT_REAL_ROBOT}: retry later.', file=sys.stderr)
    return bool(found)


def host_network_notice(command: str) -> None:
    """A notice, not a refusal: SONIC outside a private network namespace shares the host loopback with every other
    run; scripts/hb.sh then gives the run its own DDS domain and ZMQ ports (env/robot.py controller_endpoint)."""
    import socket
    from humanoid_newton.env.robot import controller_endpoint
    interfaces = sorted(name for _, name in socket.if_nameindex())
    if interfaces != ['lo']:
        domain, port, out_port = controller_endpoint()
        print(f'[hb {command}] notice: shared host network (interfaces {interfaces}); SONIC on DDS domain {domain}, '
              f'ZMQ {port}/{out_port}', file=sys.stderr)


# doctor --------------------------------------------------------------------------------------------------------------

def main_checkout() -> Path | None:
    """The main working tree when this checkout is a linked git worktree (it holds the shared environments)."""
    try:
        common = subprocess.run(['git', '-C', str(REPO_ROOT), 'rev-parse', '--git-common-dir'], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not common:
        return None
    root = (REPO_ROOT / common).resolve().parent
    return root if root != REPO_ROOT.resolve() and root.is_dir() else None


def find_environment(relative: str) -> tuple[Path | None, str]:
    """``relative`` in this checkout, else in the main checkout of a worktree; (path, where) or (None, '')."""
    for base, where in ((REPO_ROOT, 'this checkout'), (main_checkout(), 'the main checkout')):
        if base is not None and (base / relative).exists():
            return base / relative, where
    return None, ''


_VERSIONS = '''import json, sys
from importlib.metadata import PackageNotFoundError, version
def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None
print(json.dumps(dict(python=sys.version.split()[0], packages={name: installed(name) for name in sys.argv[1:]})))
'''


def interpreter_versions(python: Path, packages) -> dict:
    """Python and package versions of another interpreter, read without importing the packages."""
    done = subprocess.run([str(python), '-I', '-c', _VERSIONS, *packages], capture_output=True, text=True, timeout=60)
    return json.loads(done.stdout)


def interpreter_check(name: str, python: Path | None, where: str, packages: dict) -> Check:
    if python is None:
        return Check(name, 'fail', 'not found')
    try:
        info = interpreter_versions(python, packages)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return Check(name, 'fail', f'{python}: does not run ({type(exc).__name__}: {exc})')
    found = ', '.join(f'{package} {info["packages"][package]}' for package in packages)
    detail = f'{python} ({where}): Python {info["python"]}, {found}'
    if any(info['packages'][package] != pinned for package, pinned in packages.items()):
        return Check(name, 'warn', f'{detail}; pinned {packages}')
    return Check(name, 'ok', detail)


def sonic_checks() -> list[Check]:
    from humanoid_newton.env.registry import is_lfs_pointer
    from humanoid_newton.runtime.project_catalog import asset_file
    checks = []
    binary = REPO_ROOT / SONIC_BINARY
    if not binary.is_file() or not os.access(binary, os.X_OK):
        checks.append(Check('SONIC binary', 'fail', f'{SONIC_BINARY} missing or not executable'))
    elif is_lfs_pointer(binary):
        checks.append(Check('SONIC binary', 'fail', f'{SONIC_BINARY} is a Git LFS pointer; '
                            'restore the controller delivery before running SONIC'))
    elif shutil.which('ldd') is None:
        checks.append(Check('SONIC binary', 'ok', f'{SONIC_BINARY} (ldd unavailable: libraries not checked)'))
    else:
        library_path = ':'.join(str(REPO_ROOT / path) for path in SONIC_LIBRARY_DIRS)
        try:
            done = subprocess.run(['ldd', str(binary)], capture_output=True, text=True, timeout=30,
                                  env=dict(os.environ, LD_LIBRARY_PATH=library_path))
            missing = [line.split()[0] for line in done.stdout.splitlines() if 'not found' in line]
            if done.returncode:
                found = f'ldd failed ({done.returncode}): {(done.stderr or done.stdout).strip()}'
            else:
                found = f'libraries not found {missing}' if missing else 'libraries resolve'
            checks.append(Check('SONIC binary', 'fail' if done.returncode or missing else 'ok',
                                f'{SONIC_BINARY}: {found}'))
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append(Check('SONIC binary', 'fail', f'{SONIC_BINARY}: ldd check failed: {exc}'))
    problems, sizes = [], 0
    for asset_id, field in SONIC_MODELS:
        try:
            path = asset_file(asset_id, field)
        except (OSError, KeyError, ValueError) as exc:
            problems.append(f'{asset_id} {field}: {type(exc).__name__} {exc}')
            continue
        if not path.is_file():
            problems.append(f'{asset_id} {field}: missing {path}')
            continue
        if is_lfs_pointer(path):
            problems.append(f'{asset_id} {field}: Git LFS pointer (restore pinned HF delivery with bash install.sh)')
        sizes += path.stat().st_size
    checks.append(Check('SONIC models', 'fail' if problems else 'ok',
                        '; '.join(problems) if problems else
                        f'policy v1.1, planner v2, G1 + INSPIRE MJCF present ({sizes / 1e6:.0f} MB)'))
    runtime = [REPO_ROOT / WBC / 'runtime/cyclonedds', REPO_ROOT / WBC / 'external_dependencies/unitree_sdk2_python']
    absent = [str(path.relative_to(REPO_ROOT)) for path in runtime if not path.is_dir()]
    checks.append(Check('SONIC runtime', 'fail' if absent else 'ok',
                        f'missing {absent}' if absent else 'CycloneDDS and unitree_sdk2_python present'))
    return checks


def camera_asset_check() -> Check:
    """Check registered camera display inputs without importing a renderer or loading meshes."""
    from humanoid_newton.env.registry import is_lfs_pointer
    from humanoid_newton.runtime.project_catalog import asset_file
    problems = []
    for field in ('d455_usd', 'head_camera_bracket_stl', 'chest_camera_bracket_stl'):
        try:
            path = asset_file('robot:g1', field)
            if not path.is_file():
                problems.append(f'{field}: missing {path}')
            elif is_lfs_pointer(path):
                problems.append(f'{field}: Git LFS pointer')
        except (OSError, KeyError, ValueError) as exc:
            problems.append(f'{field}: {exc}')
    return Check('G1 camera assets', 'fail' if problems else 'ok', '; '.join(problems) if problems else
                 'registered D455 display and both brackets present (dependency closure is checked by rendering)')


def curobo_check(*, required=False) -> Check:
    """The optional planner's CPU metadata/source/import check; never start its CUDA worker."""
    installer = REPO_ROOT / 'infra/planning/install_curobo_env.sh'
    command = 'bash infra/planning/install_curobo_env.sh'
    try:
        config = json.loads((REPO_ROOT / 'configs/planning/g1_inspire_curobo.json').read_text())
        python = Path(os.environ['HB_CUROBO_PYTHON']) if os.environ.get('HB_CUROBO_PYTHON') else \
            find_environment(config['python'])[0]
        if python is None:
            return Check('cuRobo (optional)', 'fail' if required else 'skip',
                         f'not installed; required by grasp examples; install with {command}')
        source = Path(os.environ['HB_CUROBO_SOURCE']) if os.environ.get('HB_CUROBO_SOURCE') else \
            find_environment(config['source_directory'])[0]
        environment = dict(os.environ, HB_CUROBO_PYTHON=str(python))
        if source is not None:
            environment['HB_CUROBO_SOURCE'] = str(source)
        result = subprocess.run(['bash', str(installer), '--check'], capture_output=True, text=True, timeout=60,
                                env=environment)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        return Check('cuRobo (optional)', 'fail' if required else 'warn', f'{exc}; check with {command} --check')
    detail = (result.stdout if result.returncode == 0 else result.stderr or result.stdout).strip()
    return Check('cuRobo (optional)', 'ok' if result.returncode == 0 else 'fail' if required else 'warn',
                 detail or f'check exited {result.returncode}; run {command} --check')


def gpu_checks() -> list[Check]:
    if shutil.which('nvidia-smi') is None:
        return [Check('GPU', 'fail', 'nvidia-smi not found')]
    try:
        gpus = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                               '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                               '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return [Check('GPU', 'fail', f'nvidia-smi failed: {exc}')]
    checks = []
    for line in gpus.stdout.strip().splitlines():
        try:
            index, name, used, total, utilization = (field.strip() for field in line.split(','))
            free = f'{(float(total) - float(used)) / 1024:.1f} GiB free'
        except ValueError:
            checks.append(Check('GPU', 'warn', f'unparsed nvidia-smi line: {line}'))
            continue
        checks.append(Check(f'GPU {index}', 'ok', f'{name}: {used}/{total} MiB used ({free}), '
                            f'utilization {utilization} %'))
    if not checks:
        return [Check('GPU', 'fail', f'nvidia-smi reports no GPU: {gpus.stderr.strip()}')]
    jobs = [', '.join(field.strip() for field in line.split(',')) for line in apps.stdout.strip().splitlines()]
    checks.append(Check('GPU jobs', 'ok', '; '.join(f'pid {job} MiB' for job in jobs) if jobs else 'none'))
    return checks


def real_robot_check() -> Check:
    found = real_robot_processes()
    if not found:
        return Check('real robot', 'ok', f'no g1_deploy_onnx_ref on {REAL_ROBOT_INTERFACE} and no serve_aura_robot.py')
    jobs = '; '.join(f'pid {item["pid"]} {item["kind"]}' for item in found)
    return Check('real robot', 'fail', f'{jobs}: GPU commands wait until it stops (CPU work only)')


def network_namespace_check() -> Check:
    """The private loopback-only namespace scripts/hb.sh runs SONIC in."""
    probes = (('unshare --user --map-root-user --net', ['unshare', '--user', '--map-root-user', '--net', 'sh', '-c',
                                                        'ip link set lo up']),
              ('bwrap --unshare-net', ['bwrap', '--dev-bind', '/', '/', '--unshare-net', '--', 'true']))
    for name, command in probes:
        if shutil.which(command[0]) is None:
            continue
        try:
            if subprocess.run(command, capture_output=True, timeout=30).returncode == 0:
                return Check('network namespace', 'ok', f'{name} works')
        except (OSError, subprocess.SubprocessError):
            continue
    return Check('network namespace', 'fail', 'neither unshare --user --map-root-user --net nor bwrap --unshare-net '
                 'works (Ubuntu 24.04 restricts user namespaces: docs/handoff.md, Running)')


def export_check() -> Check:
    python = Path(os.environ.get('HB_EXPORT_PYTHON', EXPORT_PYTHON))
    if not python.exists():
        return Check('export interpreter', 'warn', f'optional {python} not found: exports are not loaded with '
                     'lerobot for validation')
    try:
        info = interpreter_versions(python, ['lerobot'])
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return Check('export interpreter', 'warn', f'optional {python} does not run ({type(exc).__name__}: {exc})')
    lerobot = info['packages']['lerobot']
    return Check('export interpreter', 'ok' if lerobot else 'warn',
                 f'{python}: Python {info["python"]}, lerobot {lerobot or "not installed"} (optional, loads exports)')


def run_doctor(scenes=None, *, require_curobo=False) -> int:
    from humanoid_newton.env.registry import scene_payload_checks
    checks = []
    simulator = os.environ.get('HB_SIM_PYTHON')
    if simulator:
        checks.append(interpreter_check('sim interpreter', Path(simulator), 'scripts/hb.sh', SIM_PACKAGES))
    else:
        checks.append(interpreter_check('sim interpreter', *find_environment('.venv_sim/bin/python'), SIM_PACKAGES))
    python, where = find_environment(f'{WBC}/.venv_newton312/bin/python')
    controller = interpreter_check('controller interpreter', python, where, CONTROLLER_PACKAGES)
    if python is None:
        controller = controller._replace(detail=f'{WBC}/.venv_newton312 not found: bash install.sh creates it '
                                         f'({WBC}/install_scripts/install_newton_sim.sh)')
    checks.append(controller)
    checks += sonic_checks()
    checks.append(camera_asset_check())
    checks.append(curobo_check(required=require_curobo))
    if scenes is None:
        try:
            scenes = sorted(json.loads((REPO_ROOT / 'assets/distribution.json').read_text())['scenes'])
        except (OSError, KeyError, ValueError) as exc:
            scenes = []
            checks.append(Check('scene selection', 'fail', f'Cannot read the installation manifest: {exc}'))
    for scene_id in dict.fromkeys(scenes):
        checks += [check._replace(name=f'{scene_id} {check.name}') for check in scene_payload_checks(scene_id)]
    checks += gpu_checks()
    checks.append(real_robot_check())
    checks.append(network_namespace_check())
    checks.append(export_check())
    print_checks('doctor', checks)
    failed = [check.name for check in checks if check.status == 'fail']
    print(f'[hb doctor] {"FAILED: " + ", ".join(failed) if failed else "ready"}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
