"""RoboTwin-style collection: try seeds in order until N episodes pass the acceptance gates.

    from humanoid_newton.collect.loop import run
    run('walk_to_target', 'demo_clean', episodes=20)          # or: bash scripts/hb.sh collect walk_to_target demo_clean

One TaskEnv per process: ``setup()`` once (scene build with the task layout, SONIC start, CUDA graph, start state),
then per attempt ``reset(seed, levels)`` (soft reset), the task's scripted ``play_expert()``, ``run_reward()`` and the
QA gates (``collect/qa.py``). Physics runs headless; images are rendered offline for accepted episodes only
(``hb render``), as in RoboTwin's two phases. Output under ``data/<task>/<config>/`` (relative ``out_root`` resolves
against the repository root):

    seed.txt          accepted seeds, space separated (RoboTwin format); a rerun resumes from it
    attempts.jsonl    one line per finished attempt: seed, outcome (accepted, rejected, error), failed gates, times
    summary.json      run summary, rewritten after every attempt
    episodes/<seed>/  frames.jsonl, states.jsonl, metadata.json, result.json, qa.json; rejected attempts stay here as
                      evidence and are never exported
    logs/<time>_<pid>/  the TaskEnv's scene and controller output of one collecting process (run['out_dir'])

Resume: accepted seeds come from seed.txt, and the next seed follows the last accepted or rejected attempt, so a
rejected seed is never retried. Seeds whose attempt raised an error (or were interrupted) are retried; their old
directory is kept as ``episodes/<seed>.retry-<time>``. ExpertFailure rejects the attempt; any other exception is
recorded in the episode's result.json and re-raised (a broken controller or task bug must stop the run).

Parallel collection (spec: one process per environment, each in its own network namespace): process I of N passes
``shard='I/N'`` (``hb collect ... --shard I/N``) and tries seeds seed_start + I + k N; all stop when seed.txt holds
the target. A POSIX record lock on ``.collect.lock`` keeps two processes off the same seeds.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from .qa import DEFAULT_MIN_PELVIS_Z_M, DEFAULT_PROP_TOLERANCE_M, evaluate_episode
from .recorder import EpisodeRecorder, read_jsonl, to_jsonable, write_json

REPO_ROOT = Path(__file__).resolve().parents[3]
COLLECT_CONFIG_DIR = REPO_ROOT / 'configs' / 'collect'
SEED_FILE = 'seed.txt'
ATTEMPTS_FILE = 'attempts.jsonl'
SUMMARY_FILE = 'summary.json'
EPISODES_DIR = 'episodes'
LOGS_DIR = 'logs'
REQUIRED_KEYS = ('schema_version', 'name', 'episode_num', 'randomization')


LOCK_FILE = '.collect.lock'


class CollectConfigError(ValueError):
    """A collection profile (configs/collect/<name>.yaml) that cannot be used."""


class CollectBusyError(RuntimeError):
    """Another process collects into the same run directory (or the same shard of it)."""


# -- configuration ---------------------------------------------------------------------------------------------------
def _sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=to_jsonable).encode()).hexdigest()


def load_collect_config(name_or_path) -> dict:
    """Parse ``configs/collect/<name>.yaml`` (or a YAML path); adds ``path`` and ``sha256`` of the file bytes."""
    import yaml
    from humanoid_newton.runtime.task_randomization import parse_levels
    path = Path(name_or_path)
    if path.suffix not in ('.yaml', '.yml'):
        path = COLLECT_CONFIG_DIR / f'{name_or_path}.yaml'
    if not path.is_file():
        known = sorted(p.stem for p in COLLECT_CONFIG_DIR.glob('*.yaml'))
        raise CollectConfigError(f'No collection profile {name_or_path!r} (known: {", ".join(known)})')
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or any(key not in config for key in REQUIRED_KEYS):
        raise CollectConfigError(f'{path}: needs {", ".join(REQUIRED_KEYS)}')
    if config['name'] != path.stem:
        raise CollectConfigError(f'{path}: name {config["name"]!r} must equal the file stem')
    if not isinstance(config['episode_num'], int) or config['episode_num'] < 1:
        raise CollectConfigError(f'{path}: episode_num must be a positive integer')
    config['randomization']['levels'] = list(parse_levels(config['randomization'].get('levels') or []))
    config['path'] = str(path)
    config['sha256'] = hashlib.sha256(raw).hexdigest()
    return config


def resolve_out_root(out_root) -> Path:
    path = Path(out_root)
    return path if path.is_absolute() else REPO_ROOT / path


def run_dir_for(task_id: str, config_name: str, out_root='data') -> Path:
    return resolve_out_root(out_root) / task_id / config_name


# -- run state -------------------------------------------------------------------------------------------------------
def read_seeds(run_dir: Path) -> list[int]:
    path = Path(run_dir) / SEED_FILE
    return [int(token) for token in path.read_text().split()] if path.exists() else []


def append_seed(run_dir: Path, seed: int) -> None:
    with (Path(run_dir) / SEED_FILE).open('a') as handle:  # RoboTwin writes "<seed> " per accepted seed
        handle.write(f'{int(seed)} ')


def read_attempts(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / ATTEMPTS_FILE
    return read_jsonl(path) if path.exists() else []


def parse_shard(text) -> tuple[int, int]:
    """``'I/N'`` -> (I, N): this process tries the seeds seed_start + I + k N."""
    try:
        index, count = (int(part) for part in str(text).split('/'))
    except ValueError:
        raise CollectConfigError(f'shard must be I/N, e.g. 0/2, not {text!r}') from None
    if count < 1 or not 0 <= index < count:
        raise CollectConfigError(f'shard {text!r}: need 0 <= I < N')
    return index, count


def next_seed(run_dir: Path, seed_start: int, shard: tuple[int, int] = (0, 1)) -> int:
    """First seed of this shard after its accepted or rejected attempts (never below ``seed_start + I``)."""
    index, count = shard
    first = int(seed_start) + index
    tried = set(read_seeds(run_dir))
    tried.update(a['seed'] for a in read_attempts(run_dir) if a.get('outcome') in ('accepted', 'rejected'))
    return max([first, *(seed + count for seed in tried if seed >= first and (seed - first) % count == 0)])


@contextmanager
def run_lock(run_dir: Path, shard: tuple[int, int] = (0, 1)):
    """POSIX record lock on ``<run_dir>/.collect.lock``: an unsharded run locks the whole file, shard I locks byte I,
    so two processes never try the same seeds (concurrent shards must use the same N)."""
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    with (Path(run_dir) / LOCK_FILE).open('a+') as handle:
        index, count = shard
        try:
            if count == 1:
                fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, index)
        except OSError:
            what = 'this run' if count == 1 else f'shard {index}/{count} of this run (or an unsharded run)'
            raise CollectBusyError(f'another process is collecting {what}: {run_dir}') from None
        yield


def summarize_run(run_dir: Path) -> dict:
    """Counts and means from seed.txt and attempts.jsonl (all invocations of the run)."""
    run_dir = Path(run_dir)
    attempts = read_attempts(run_dir)
    finished = [a for a in attempts if a.get('outcome') in ('accepted', 'rejected')]
    accepted = [a for a in finished if a['outcome'] == 'accepted']
    sim = [a['sim_s'] for a in accepted if a.get('sim_s') is not None]
    wall = [a['wall_s'] for a in finished if a.get('wall_s') is not None]
    return {'run_dir': str(run_dir), 'task': run_dir.parent.name, 'config': run_dir.name,
            'accepted': len(read_seeds(run_dir)), 'attempted': len(finished),
            'errors': sum(a.get('outcome') == 'error' for a in attempts),
            'success_rate': len(accepted) / len(finished) if finished else None,
            'mean_episode_sim_s': sum(sim) / len(sim) if sim else None,
            'mean_attempt_wall_s': sum(wall) / len(wall) if wall else None,
            'accepted_seeds': read_seeds(run_dir)}


def provenance() -> dict:
    """Code and host identity of a run (best effort: a missing git is recorded, not fatal)."""
    info = {'python': sys.version.split()[0], 'interpreter': sys.executable, 'host': platform.node(),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'repo': str(REPO_ROOT)}
    try:
        info['git_commit'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, capture_output=True,
                                            text=True, timeout=30, check=True).stdout.strip()
        info['git_dirty'] = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                                cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
                                                check=True).stdout.strip())
    except (OSError, subprocess.SubprocessError) as exc:
        info['git_error'] = f'{type(exc).__name__}: {exc}'
    return info


def is_expert_failure(exc: BaseException) -> bool:
    """``ExpertFailure`` (env/task_env.py) or a subclass, matched by name so the loop imports no simulator code."""
    return any(cls.__name__ == 'ExpertFailure' for cls in type(exc).__mro__)


def _now() -> str:
    return datetime.now().isoformat(timespec='seconds')


# -- one attempt -----------------------------------------------------------------------------------------------------
def _qa_settings(config: dict, task_config: dict) -> dict:
    qa = dict(config.get('qa') or {})
    task_qa = dict(task_config.get('qa') or {})
    return {'prop_tolerance_m': float(qa.get('prop_tolerance_m', DEFAULT_PROP_TOLERANCE_M)),
            'min_pelvis_z_m': float(task_qa.get('min_pelvis_z_m', qa.get('min_pelvis_z_m', DEFAULT_MIN_PELVIS_Z_M))),
            'movable_objects': tuple(task_qa.get('movable_objects') or ())}


def run_attempt(env, run_dir: Path, seed: int, levels, config: dict, *, task_config_sha256: str, provenance_info: dict,
                log=print) -> tuple[dict, dict]:
    """Reset, play the expert while recording, check; returns (result, qa) of the episode directory."""
    task_id = env.id
    episode_dir = Path(run_dir) / EPISODES_DIR / str(seed)
    if episode_dir.exists():  # an earlier attempt of this seed raised or was interrupted: keep it as evidence
        kept = episode_dir.with_name(f'{seed}.retry-{datetime.now():%Y%m%d_%H%M%S_%f}')
        episode_dir.rename(kept)
        log(f'[collect] seed {seed}: earlier unfinished attempt kept as {kept.name}')
    recorder = EpisodeRecorder(episode_dir, task_id=task_id, config_name=config['name'], seed=seed, levels=levels)
    identity = {'instruction': env.config.get('instruction'), 'scene': env.config.get('scene'),
                'task_config_sha256': task_config_sha256, 'collect_config_sha256': config['sha256'],
                'collect_config': config['name'], 'provenance': provenance_info, 'started_at': _now()}
    t0 = time.perf_counter()
    reset_obs = env.reset(seed, tuple(levels))
    t1 = time.perf_counter()
    randomization = reset_obs.get('randomization') if isinstance(reset_obs, dict) else None
    recorder.begin(env)
    failure = None
    try:
        env.play_expert()
    except Exception as exc:
        if not is_expert_failure(exc):
            recorder.finish({**identity, 'success': False, 'reward': None, 'stop_reason': 'error',
                             'error': traceback.format_exc(), 'randomization': randomization,
                             'notices': list(getattr(env, 'notices', None) or []),
                             'wall_s': {'reset': t1 - t0, 'expert': time.perf_counter() - t1}})
            raise
        failure = str(exc) or type(exc).__name__
    finally:
        recorder.detach()
    t2 = time.perf_counter()
    reward = bool(env.run_reward())
    predicates = getattr(getattr(env, 'reward', None), 'last', None)
    try:
        score = env.get_score()
    except NotImplementedError:
        score = None
    t3 = time.perf_counter()
    result = recorder.finish({
        **identity, 'success': bool(reward and failure is None), 'reward': reward, 'predicates': predicates,
        'score': score, 'stop_reason': 'expert_failure' if failure else 'completed', 'expert_failure': failure,
        'stage': getattr(env, 'stage', None), 'randomization': randomization,
        'notices': list(getattr(env, 'notices', None) or []),
        'wall_s': {'reset': t1 - t0, 'expert': t2 - t1, 'reward': t3 - t2, 'total': t3 - t0}})
    qa = evaluate_episode(episode_dir, **_qa_settings(config, env.config))
    return result, qa


# -- the run ---------------------------------------------------------------------------------------------------------
def run(task_id: str, config_name: str, *, episodes: int | None = None, seed_start: int | None = None,
        out_root='data', max_attempts: int | None = None, shard=None, env=None, log=print,
        stop_after_failure: bool = False) -> dict:
    """Collect until ``episodes`` accepted episodes exist in ``data/<task>/<config>/``; returns the run summary.

    ``episodes``, ``seed_start`` and ``max_attempts`` default to the profile's ``episode_num``, ``seed_start`` and
    ``max_attempts`` (``max_attempts`` counts the attempts of this invocation; null means no cap). ``shard`` (I, N)
    or ``'I/N'`` lets N processes (each in its own network namespace) share one run: process I tries the seeds
    seed_start + I + k N and every process stops when seed.txt holds ``episodes`` seeds. ``env`` is an unset-up
    TaskEnv to use instead of ``registry.load_task(task_id, run=...)`` (tests); when there is work the loop calls its
    ``setup()`` once and ``close()`` at the end.

    The loop always stops after an attempt in which the robot fell (SONIC does not stand or walk again in that
    process; ``stop_reason`` ``restart_needed``, ``hb collect`` exits 4 so a supervisor starts a fresh process, which
    resumes after that seed). ``stop_after_failure`` stops after any expert failure too (a task whose expert can stop
    mid-task, squatting or holding, after which SONIC's walk stalls in the next attempt).
    """
    config = load_collect_config(config_name)
    target = int(episodes if episodes is not None else config['episode_num'])
    first_seed = int(seed_start if seed_start is not None else config.get('seed_start', 0))
    limit = max_attempts if max_attempts is not None else config.get('max_attempts')
    levels = tuple(config['randomization']['levels'])
    shard = (0, 1) if shard is None else parse_shard(shard) if isinstance(shard, str) else parse_shard('%d/%d' % shard)
    run_dir = run_dir_for(task_id, config['name'], out_root)
    (run_dir / EPISODES_DIR).mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir, shard):
        return _run_locked(task_id, config, run_dir, target=target, first_seed=first_seed, limit=limit,
                           levels=levels, shard=shard, env=env, log=log, stop_after_failure=stop_after_failure)


def recorded_rate(run_dir: Path):
    """The recording rate (Hz) of the episodes already in ``run_dir``, or None for a run without episodes. An episode's
    ``metadata.json`` carries ``frame_fps`` when it is not 30."""
    for metadata in sorted((Path(run_dir) / EPISODES_DIR).glob('*/metadata.json')):
        try:
            return int(json.loads(metadata.read_text()).get('frame_fps') or 30)
        except (OSError, ValueError):
            continue
    return None


def check_run_rate(run_dir: Path, config: dict, rate: int) -> None:
    """A run directory holds one recording rate: refuse to record ``rate`` (the TaskEnv's ``frame_fps``) into a run
    whose episodes have another (a 30 Hz dataset must not silently continue at 50 Hz)."""
    existing = recorded_rate(run_dir)
    if existing is not None and existing != rate:
        raise CollectConfigError(f'{run_dir} holds {existing} Hz episodes but profile {config["name"]!r} records at '
                                 f'{rate} Hz; continue it at its own rate (e.g. its recipe\'s frozen commit, or '
                                 f'frame_fps: {existing}) or collect into a new run directory')


def _run_locked(task_id: str, config: dict, run_dir: Path, *, target: int, first_seed: int, limit, levels,
                shard: tuple[int, int], env, log, stop_after_failure: bool = False) -> dict:
    accepted = read_seeds(run_dir)
    seed = next_seed(run_dir, first_seed, shard)
    log(f'[collect] {task_id} / {config["name"]}: {len(accepted)} of {target} accepted, next seed {seed}, '
        f'levels {"+".join(levels) or "none"}' + (f', shard {shard[0]}/{shard[1]}' if shard[1] > 1 else '')
        + f' -> {run_dir}')
    started, attempts_now, setup_s = _now(), 0, None
    if len(accepted) >= target:
        summary = _write_summary(run_dir, config, target, started, stop_reason='complete', setup_s=None)
        log(f'[collect] nothing to do: {summary["accepted"]} accepted (target {target})')
        return summary
    if env is None:
        from humanoid_newton.env.registry import load_task
        logs = run_dir / LOGS_DIR / f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'  # scene/controller logs per process
        env = load_task(task_id, run={**{k: v for k, v in config.items() if k not in ('path', 'sha256')},
                                      'mode': 'collect', 'config_name': config['name'], 'run_dir': str(run_dir),
                                      'out_dir': str(logs), 'levels': list(levels), 'shard': list(shard)})
    check_run_rate(run_dir, config, int(getattr(env, 'frame_fps', 30)))  # as the recorder: no attribute = 30 Hz
    info = provenance()
    task_config_sha256 = _sha256_json(env.config)
    stop_reason = 'interrupted'  # until the loop ends normally or an attempt raises
    t0 = time.perf_counter()
    try:
        env.setup()
        setup_s = time.perf_counter() - t0
        while len(accepted) < target and (limit is None or attempts_now < limit):  # accepted: all shards
            attempts_now += 1
            t_attempt = time.perf_counter()
            try:
                result, qa = run_attempt(env, run_dir, seed, levels, config, task_config_sha256=task_config_sha256,
                                         provenance_info=info, log=log)
            except Exception as exc:
                _append_attempt(run_dir, {'seed': seed, 'outcome': 'error', 'error': f'{type(exc).__name__}: {exc}',
                                          'wall_s': time.perf_counter() - t_attempt, 'finished_at': _now()})
                stop_reason = 'error'
                raise
            outcome = 'accepted' if qa['accepted'] else 'rejected'
            if qa['accepted']:
                append_seed(run_dir, seed)
            accepted = read_seeds(run_dir)  # other shards append too
            _append_attempt(run_dir, {
                'seed': seed, 'outcome': outcome, 'success': result['success'],
                'stop_reason': result['stop_reason'], 'expert_failure': result.get('expert_failure'),
                'failed': qa['failed'], 'frames': result['recording']['frames'],
                'sim_s': result['recording']['sim_duration_s'], 'wall_s': time.perf_counter() - t_attempt,
                'finished_at': _now()})
            why = ', '.join(qa['failed']) + (f': {result["expert_failure"]}' if result.get('expert_failure') else '')
            log(f'[collect] seed {seed}: {outcome}' + (f' ({why})' if qa['failed'] else '')
                + f'  [{len(accepted)}/{target}]')
            seed += shard[1]
            _write_summary(run_dir, config, target, started, stop_reason='running', setup_s=setup_s)
            fell = 'robot fell' in str(result.get('expert_failure') or '') or 'robot_standing' in qa['failed']
            if fell or (stop_after_failure and result.get('stop_reason') == 'expert_failure'):
                # After a fall, or after an expert stopped mid-task (squatting, holding), SONIC no longer walks reliably
                # in this process (later attempts fell or their walk stalled). Stop; a supervisor restarts the process,
                # which resumes after this seed (exit 4).
                stop_reason = 'restart_needed'
                break
        else:
            stop_reason = 'complete' if len(accepted) >= target else 'max_attempts'
    finally:
        env.close()
        summary = _write_summary(run_dir, config, target, started, stop_reason=stop_reason, setup_s=setup_s)
    log(f'[collect] {stop_reason}: {summary["accepted"]} accepted of {summary["attempted"]} attempted '
        f'({summary["errors"]} errors) in {run_dir}')
    return summary


def _append_attempt(run_dir: Path, entry: dict) -> None:
    with (Path(run_dir) / ATTEMPTS_FILE).open('a') as handle:
        handle.write(json.dumps(entry, default=to_jsonable) + '\n')


def _write_summary(run_dir: Path, config: dict, target: int, started: str, *, stop_reason: str, setup_s) -> dict:
    summary = summarize_run(run_dir)
    summary.update({'target': target, 'collect_config': config['name'], 'collect_config_sha256': config['sha256'],
                    'levels': config['randomization']['levels'], 'started_at': started, 'updated_at': _now(),
                    'stop_reason': stop_reason, 'setup_wall_s': setup_s})
    write_json(Path(run_dir) / SUMMARY_FILE, summary)
    return summary
