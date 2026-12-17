"""Collection commands behind ``bash scripts/hb.sh collect | render | export | summarize`` (cli/hb.py delegates here).

    python -m humanoid_newton.collect.cli collect walk_to_target demo_clean [--episodes 20] [--seed-start 0]
    python -m humanoid_newton.collect.cli render walk_to_target demo_clean        # offline render, accepted episodes
    python -m humanoid_newton.collect.cli export walk_to_target demo_clean        # LeRobot v2.1 (pyarrow + PyAV)
    python -m humanoid_newton.collect.cli summarize                               # table of every run under data/

Exit codes: 0 ok, 1 data or environment error, 2 usage, 3 incomplete (run stopped at max_attempts, renderer or
renders missing). Imports are deferred: summarize and export load no simulator; collect loads the task's TaskEnv.
A collect invocation that attempted seeds (or raised) appends one row to ``evaluation/runners/task_data/<task>/rollouts.md``.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

RENDERER = 'humanoid_newton.rendering.episode_render'
REPO_ROOT = Path(__file__).resolve().parents[3]
# Compatibility interpreter for older environments missing native export dependencies: HB_EXPORT_PYTHON,
# else the sibling GR00T checkout's
# data-collection venv (as cli/hb.py's EXPORT_PYTHON).
EXPORT_PYTHON = Path(os.environ.get('HB_EXPORT_PYTHON')
                     or REPO_ROOT.parent / 'GR00T-WholeBodyControl/.venv_data_collection/bin/python')


def _parser(command: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog=f'hb {command}', description=__doc__.split('\n\n')[0],
                                   formatter_class=argparse.RawDescriptionHelpFormatter)


def _add_run_target(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('task', nargs='?', help='task id (configs/tasks/<id>.yaml)')
    parser.add_argument('config', nargs='?', default='demo_clean', help='collection profile (configs/collect/)')
    parser.add_argument('--out-root', default='data', help='data root; relative paths resolve against the repository')
    parser.add_argument('--run-dir', type=Path, help='a run directory data/<task>/<config> instead of task/config')


def _run_dir(args, parser) -> Path:
    from .loop import run_dir_for
    if args.run_dir is not None:
        return args.run_dir.resolve()
    if not args.task:
        parser.error('give a task id (and optionally a config) or --run-dir')
    return run_dir_for(args.task, args.config, args.out_root)


# -- collect ---------------------------------------------------------------------------------------------------------
def collect(argv: list[str]) -> int:
    parser = _parser('collect')
    parser.add_argument('task', help='task id (configs/tasks/<id>.yaml)')
    parser.add_argument('config', nargs='?', default='demo_clean', help='collection profile (configs/collect/)')
    parser.add_argument('--episodes', type=int, help='accepted episodes to reach (default: the profile episode_num)')
    parser.add_argument('--seed-start', type=int, help='first seed of a fresh run (default: the profile seed_start)')
    parser.add_argument('--max-attempts', type=int, help='attempts in this invocation (default: the profile)')
    parser.add_argument('--shard', help='I/N: this is process I of N sharing the run (seeds seed_start + I + k N)')
    parser.add_argument('--out-root', default='data', help='data root; relative paths resolve against the repository')
    parser.add_argument('--stop-after-failure', action='store_true',
                        help='also stop (exit 4) after an expert failure, not only after a fall, for a supervisor to '
                             'restart the process (tasks whose next attempt stalls after a mid-task failure)')
    args = parser.parse_args(argv)
    from humanoid_newton.env.registry import TaskConfigError
    from .loop import CollectBusyError, CollectConfigError, read_attempts, run, run_dir_for
    run_dir = run_dir_for(args.task, Path(args.config).stem, args.out_root)
    before, started = len(read_attempts(run_dir)), datetime.now()
    try:
        summary = run(args.task, args.config, episodes=args.episodes, seed_start=args.seed_start,
                      out_root=args.out_root, max_attempts=args.max_attempts, shard=args.shard,
                      stop_after_failure=args.stop_after_failure)
    except (CollectConfigError, TaskConfigError) as exc:
        print(f'[collect] {exc}', file=sys.stderr)
        return 2
    except CollectBusyError as exc:
        print(f'[collect] {exc}', file=sys.stderr)
        return 1
    except BaseException as exc:
        _log_rollout(args.task, argv, run_dir, before, started, f'{type(exc).__name__}: {exc}'[:300])
        raise
    _log_rollout(args.task, argv, run_dir, before, started)
    return {'complete': 0, 'restart_needed': 4}.get(summary['stop_reason'], 3)  # 4: restart the process and resume


def _log_rollout(task: str, argv: list[str], run_dir: Path, before: int, started: datetime, error=None) -> None:
    """This invocation's row in evaluation/runners/task_data/<task>/rollouts.md: the seeds it tried and the run's totals."""
    from .loop import SUMMARY_FILE, read_attempts, summarize_run
    from .rollouts import append_rollout
    tried = sorted(attempt['seed'] for attempt in read_attempts(run_dir)[before:])
    if not tried and error is None:
        return  # nothing attempted (the target was already reached)
    path = run_dir / SUMMARY_FILE
    summary = json.loads(path.read_text()) if path.exists() else summarize_run(run_dir)
    seeds = '-' if not tried else str(tried[0]) if len(tried) == 1 else f'{tried[0]}-{tried[-1]}'
    levels = '+'.join(summary.get('levels') or []) or 'none'
    result = (f'{summary["accepted"]} accepted of {summary["attempted"]} attempted '
              f'(target {summary.get("target", "?")}, {summary.get("stop_reason", "unknown")})')
    append_rollout(task, f'{started:%Y%m%d_%H%M%S}_collect_{run_dir.name}', ' '.join(['hb collect', *argv]),
                   f'{seeds} / {levels}', f'error: {error}; {result}' if error else result, run_dir)


# -- render ----------------------------------------------------------------------------------------------------------
def render(argv: list[str]) -> int:
    parser = _parser('render')
    _add_run_target(parser)
    parser.add_argument('--episode-dir', type=Path, help='render this one episode directory')
    parser.add_argument('--views', nargs='+', help='video views (default: the profile render_views.views)')
    parser.add_argument('--size', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'), help='default: profile, 640 480')
    parser.add_argument('--fps', type=int, help='default: the profile render_views.fps (30)')
    parser.add_argument('--force', action='store_true', help='render again although the videos exist')
    parser.add_argument('--every', type=int, default=1,
                        help='a review render: every Nth recorded frame only, at fps/N, into <episode>/every<N>/ '
                             '(15: the 2 frames per second a frame-by-frame review reads, about 15 times faster; '
                             'the dataset videos stay untouched)')
    args = parser.parse_args(argv)
    from .loop import EPISODES_DIR, CollectConfigError, load_collect_config, read_seeds
    settings = {'views': ['ego_view', 'chest'], 'size': [640, 480], 'fps': 30}
    if args.episode_dir is None:
        run_dir = _run_dir(args, parser)
        try:
            settings.update(load_collect_config(run_dir.name).get('render_views') or {})
        except CollectConfigError:
            pass  # a run of a profile that no longer exists: the real camera format above
        episodes = [run_dir / EPISODES_DIR / str(seed) for seed in read_seeds(run_dir)]
    else:
        episodes = [args.episode_dir.resolve()]
    views = tuple(args.views or settings['views'])
    size = tuple(args.size or settings['size'])
    fps = int(args.fps or settings['fps'])
    out = (lambda ep: ep) if args.every == 1 else (lambda ep: ep / f'every{args.every}')  # episode_render.review_dir
    todo = [ep for ep in episodes if args.force or not all((out(ep) / f'{view}.mp4').exists() for view in views)]
    if not todo:
        print(f'[render] nothing to render: {len(episodes)} accepted episodes already have {", ".join(views)} videos')
        return 0
    if importlib.util.find_spec(RENDERER) is None:
        print(f'[render] the offline renderer is the next step: {RENDERER}.render_episode(episode_dir, views={views}, '
              f'size={size}, fps={fps}) does not exist yet. {len(todo)} accepted episodes wait for videos, e.g. '
              f'{todo[0]} (inputs: states.jsonl + metadata.json; outputs: <view>.mp4 per view, one image per '
              f'recorded frame, rendered through humanoid_newton.rendering.splat_render).', file=sys.stderr)
        return 3
    from humanoid_newton.rendering.episode_render import EpisodeRenderError, render_episode
    failed = []
    for episode_dir in todo:
        print(f'[render] {episode_dir}', flush=True)
        try:
            render_episode(episode_dir, views=views, size=size, fps=fps, every=args.every)
        except EpisodeRenderError as exc:  # this episode cannot be rendered as recorded: report it, render the rest
            print(f'[render] cannot render {episode_dir}: {exc}', file=sys.stderr)
            failed.append(episode_dir)
    return 1 if failed else 0


# -- export ----------------------------------------------------------------------------------------------------------
def export(argv: list[str]) -> int:
    parser = _parser('export')
    _add_run_target(parser)
    parser.add_argument('--out-dir', type=Path, help='dataset directory (default: <run_dir>/lerobot)')
    parser.add_argument('--overwrite', action='store_true', help='rebuild an existing export')
    parser.add_argument('--schema', type=Path,
                        help='schema JSON (default: configs/collect/lerobot_g1_inspire_v21.json)')
    args = parser.parse_args(argv)
    run_dir = _run_dir(args, parser)
    missing = [name for name in ('pyarrow', 'av', 'scipy') if importlib.util.find_spec(name) is None]
    if missing:
        python = Path(os.environ.get('HB_EXPORT_PYTHON') or EXPORT_PYTHON)
        if os.environ.get('HB_EXPORT_DELEGATED') or not python.exists():
            print(f'[export] {" and ".join(missing)} not available in {sys.executable}; run the export with an '
                  f'environment repaired by bash install.sh --scene <scene_id>. A legacy alternative is '
                  f'PYTHONPATH=src {python} -m humanoid_newton.collect.cli export '
                  f'... (or set HB_EXPORT_PYTHON)', file=sys.stderr)
            return 1
        print(f'[export] {" and ".join(missing)} not in {sys.executable}: exporting with {python}', file=sys.stderr)
        path = os.pathsep.join(p for p in (str(REPO_ROOT / 'src'), os.environ.get('PYTHONPATH', '')) if p)
        env = dict(os.environ, HB_EXPORT_DELEGATED='1', PYTHONPATH=path)
        return subprocess.run([str(python), '-m', 'humanoid_newton.collect.cli', 'export', *argv], env=env).returncode
    from .lerobot_export import ExportError, MissingVideosError, export_run
    try:
        export_run(run_dir, out_dir=args.out_dir, overwrite=args.overwrite, schema_path=args.schema)
    except MissingVideosError as exc:
        print(f'[export] {exc}', file=sys.stderr)
        return 3
    except ExportError as exc:
        print(f'[export] {exc}', file=sys.stderr)
        return 1
    return 0


# -- summarize -------------------------------------------------------------------------------------------------------
def _fmt(value, pattern='{:.1f}') -> str:
    return '-' if value is None else pattern.format(value)


def summarize(argv: list[str]) -> int:
    parser = _parser('summarize')
    parser.add_argument('root', nargs='?', default='data', help='data root or one run directory (default: data)')
    parser.add_argument('--json', action='store_true', help='print the summaries as JSON')
    args = parser.parse_args(argv)
    from .loop import ATTEMPTS_FILE, SEED_FILE, resolve_out_root, summarize_run
    root = resolve_out_root(args.root)
    if (root / SEED_FILE).exists() or (root / ATTEMPTS_FILE).exists():
        runs = [root]
    else:
        runs = sorted({path.parent for name in (SEED_FILE, ATTEMPTS_FILE) for path in root.glob(f'*/*/{name}')})
    summaries = [summarize_run(run) for run in runs]
    if args.json:
        print(json.dumps(summaries, indent=1))
        return 0
    if not summaries:
        print(f'[summarize] no collection runs under {root}')
        return 0
    print('| task | config | attempted | accepted | success rate | mean episode s (sim) | mean attempt s (wall) | '
          'errors | exported |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
    for s in summaries:
        exported = (Path(s['run_dir']) / 'lerobot' / 'meta' / 'info.json').exists()
        rate = None if s['success_rate'] is None else 100 * s['success_rate']
        print(f'| {s["task"]} | {s["config"]} | {s["attempted"]} | {s["accepted"]} | {_fmt(rate, "{:.0f} %")} | '
              f'{_fmt(s["mean_episode_sim_s"])} | {_fmt(s["mean_attempt_wall_s"])} | {s["errors"]} | '
              f'{"yes" if exported else "no"} |')
    return 0


COMMANDS = {'collect': collect, 'render': render, 'export': export, 'summarize': summarize}


def main(command: str, argv: list[str]) -> int:
    """Entry for cli/hb.py: ``main('collect', ['walk_to_target', 'demo_clean'])``; returns the exit code."""
    handler = COMMANDS.get(command)
    if handler is None:
        print(f'unknown collection command {command!r}; one of {", ".join(COMMANDS)}', file=sys.stderr)
        return 2
    try:
        return handler(list(argv))
    except SystemExit as exc:  # argparse: --help (0) or a usage error (2)
        return exc.code if isinstance(exc.code, int) else 2


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
