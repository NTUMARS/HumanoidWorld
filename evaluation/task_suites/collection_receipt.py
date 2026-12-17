"""Freeze code, checkpoint, asset and runtime identities for native 50 Hz tasks."""
import json
from pathlib import Path
import subprocess
from .runtime_receipt import digest, distribution_version, source_commit
from .sonic_runtime import require_standard_sonic

ROOT = Path(__file__).resolve().parents[2]


def build_receipt(args, cases):
    from policy_client import resolve_policy
    from .collection_startup import prepare as prepare_startup
    _,motion=prepare_startup(args.task)
    sources = set()
    for directory in ('src/humanoid_newton', 'evaluation/task_suites', 'evaluation/a2', 'evaluation/a26'):
        sources.update((ROOT/directory).rglob('*.py'))
    for name in ('evaluation/policy_client.py', 'evaluation/serve_policy.py', 'evaluation/live_cameras.py',
                 'evaluation/collection_install.py', 'evaluation/collection_releases.json',
                 'evaluation/collection_startup_files.json',
                 'assets/index.json', 'configs/index.json'):
        sources.add(ROOT/name)
    policies = {}
    for name in args.policy:
        cfg = resolve_policy(name)
        checkpoint = Path(cfg['checkpoint_path'])
        if not checkpoint.is_absolute():
            checkpoint = ROOT/checkpoint
        policies[name] = dict(adapter_sha256=digest(Path(cfg['folder'])/'model.py'),
                              action_space=cfg['action_space'],
                              files={p.name: digest(p) for p in checkpoint.iterdir()
                                     if p.name in ('model.pt', 'config.json', 'protocol.json')})
    task = args.task.lower()
    sources.update((ROOT/f'evaluation/{task}').glob('*.json'))
    sources.update((ROOT/'configs/tasks').glob(task+'_*.yaml'))
    for prefix in ('a2', 'a26'):
        sources.update((ROOT/'configs/scenes').glob(prefix+'*.json'))
        for group in ('scenes', 'objects'):
            for folder in (ROOT/f'assets/{group}/project').glob(prefix+'*'):
                sources.update(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json','.usda'))
    return dict(task=args.task, protocol=args.task_protocol, source_commit=source_commit(),
                source_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources)},
                policies=policies, frame_fps=50, action_chunk=16, budget_s=args.budget_s,
                startup_motion=motion,runtime_distribution_sha256=digest(ROOT/'assets/runtime_distribution.json'),
                cases=cases, sonic_sha256=digest(require_standard_sonic()),
                runtime={pkg: distribution_version(pkg) for pkg in
                         ('ovrtx','ovstage','isaaclab-ov','newton','warp-lang','torch','numpy')})
