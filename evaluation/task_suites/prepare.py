"""One command from a fresh install to runnable A3/A7 evaluations: everything comes from the task configuration.

    python -m evaluation.task_suites.prepare --task A3 --inputs $INPUTS/a3 --models $MODELS --family ode

1. Assets: every file of evaluation/task_suites/training_assets.json for the task (common, training room, task)
   and the configuration's ``downloads.assets.include`` patterns that is missing is taken from the asset library
   (scripts/g1.sh --download installs them). Files already present (e.g. tracked in git) are never replaced.
2. Checkpoints (``--models``, ``--family``): the pinned revision and path of each benchmark model
   (checkpoints_20261128.json) into ``$MODELS/<family>/<revision>/<prefix>``, the layout register_checkpoint expects.
3. A3 cases (``--inputs``): the 350 case archives compiled from the configuration (compile_case), skipping cases
   already compiled from the same configuration.

Checkpoints come from the public model repositories (network access to the Hugging Face Hub, or HF_ENDPOINT to a
mirror); no token is needed.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path
import sys
import tempfile

from . import task_config
from .training_render import ASSET_FILE

REPO = task_config.REPO


def fetch_assets(task: str, config: dict) -> list[str]:
    from evaluation.hb_eval.hub import hf_hub_download

    source = config['downloads']['assets']
    inputs = json.loads(ASSET_FILE.read_text(encoding='utf-8'))
    wanted = {*inputs['common'], *inputs['training_room'], *inputs[task]}
    patterns = source.get('include', [])
    if patterns:
        # the file list of the pinned revision, installed with the asset library
        listing = REPO / 'cache/hf_listings' / f"{source['dataset'].replace('/', '__')}@{source['revision']}.json"
        if not listing.is_file():
            from evaluation.hb_eval.assets import install_release_file, release_record
            relative = listing.relative_to(REPO).as_posix()
            record = release_record(relative)
            if record is None:
                return [f'{relative}: not in the asset library']
            install_release_file(relative, record)
        published = json.loads(listing.read_text(encoding='utf-8'))
        for name in published:
            if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
                wanted.add(name)
    problems, fetched = [], 0
    with tempfile.TemporaryDirectory(prefix='hb_assets_') as scratch:
        for relative in sorted(wanted):
            target = REPO / relative
            if target.is_file():
                continue
            try:
                downloaded = Path(hf_hub_download(source['dataset'], relative, repo_type='dataset',
                                                  revision=source['revision'], local_dir=scratch))
            except Exception as error:  # the hub raises several types for a missing file
                problems.append(f'{relative}: not in {source["dataset"]}@{source["revision"][:8]} ({type(error).__name__})')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(downloaded.read_bytes())
            fetched += 1
    print(f'assets: {len(wanted)} checked, {fetched} downloaded, {len(problems)} problems', flush=True)
    return problems


def fetch_checkpoints(task: str, config: dict, models: Path, families: list[str]) -> list[str]:
    from evaluation.hb_eval.hub import snapshot_download
    from .register_checkpoint import verify_files

    lock = json.loads((REPO / config['downloads']['checkpoints']).read_text(encoding='utf-8'))
    records = [r for r in lock if r['task'] == task.lower()]
    known = sorted(r['repo'].rsplit('/', 1)[1] for r in records)
    if families == ['all']:
        families = known
    problems = []
    for family in families:
        if family not in known:
            problems.append(f'no {task} checkpoint for family {family!r} (known: {", ".join(known)})')
            continue
        record, = [r for r in records if r['repo'].endswith('/' + family)]
        root = models / family / record['revision']
        snapshot_download(record['repo'], revision=record['revision'], allow_patterns=[record['prefix'] + '/**'],
                          local_dir=root)
        try:
            verify_files(root / record['prefix'], record)
        except (OSError, ValueError) as error:
            problems.append(f'{family}: {error}')
            continue
        print(f'checkpoint {family}: {root / record["prefix"]}', flush=True)
    return problems


def compile_inputs(config_path: Path | None, config: dict, inputs: Path) -> int:
    from .a3.case_inputs import case_paths
    from .a3.compile_case import compile_case
    from .prepare_runs import select_cases

    digest = task_config.sha256('A3', config_path)
    source = task_config.initial_state(config)
    shared = task_config.initial_scene(config)
    compiled = 0
    for case in select_cases('A3', 'all', None):
        archive, receipt = case_paths(inputs, case['case_id'])
        if receipt.is_file():
            if json.loads(receipt.read_text(encoding='utf-8')).get('task_config_sha256') == digest:
                continue
            raise ValueError(f'{inputs} holds cases from another task configuration; use an empty --inputs directory')
        compile_case(source, archive, case, config, digest, shared)
        compiled += 1
    print(f'A3 cases: {compiled} compiled into {inputs}', flush=True)
    return compiled


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, type=str.upper, choices=('A3', 'A7'))
    parser.add_argument('--task-config', type=Path, help='default configs/tasks/<task>.yaml')
    parser.add_argument('--inputs', type=Path, help='A3: directory for the compiled case archives')
    parser.add_argument('--models', type=Path, help='checkpoint root ($MODELS)')
    parser.add_argument('--family', action='append', default=[],
                        help='checkpoint family to download (act, fm-dit, groot, psi0, flash, ode or all); repeatable')
    parser.add_argument('--skip-assets', action='store_true')
    args = parser.parse_args()
    if args.family and args.models is None:
        parser.error('--family needs --models')
    if args.inputs is not None and args.task != 'A3':
        parser.error('--inputs is for A3 (A7 runs from its reference in the repository)')
    config = task_config.load(args.task, args.task_config)
    problems = []
    if not args.skip_assets:
        problems += fetch_assets(args.task, config)
    if args.family:
        problems += fetch_checkpoints(args.task, config, args.models.resolve(), args.family)
    if args.inputs is not None:
        compile_inputs(args.task_config, config, args.inputs)
    if not args.skip_assets and not problems:
        from .training_render import validate_assets
        try:
            validate_assets(args.task)
        except (OSError, ValueError, KeyError) as error:
            problems.append(f'asset validation: {error}')
    for problem in problems:
        print('problem:', problem, file=sys.stderr)
    if problems:
        return 1
    print(f'{args.task} ready (task configuration {task_config.config_path(args.task, args.task_config)}, '
          f'sha256 {task_config.sha256(args.task, args.task_config)[:12]})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
