#!/usr/bin/env python3
"""Train a benchmark baseline on a task's dataset.

    .venvs/baselines/bin/python training/train.py --list
    .venvs/baselines/bin/python training/train.py --task a3 --model gr00t --prepare             # once, no GPU
    .venvs/baselines/bin/python training/train.py --task a3 --model gr00t --name first          # on each node

Large models (gr00t, psi_zero, fastwam) need `python training/install.py <model>` first. The small ones (act, dp,
fm_dit, flash, ode_mlp, ode_dit) run on one GPU through evaluation/train.py, with the same in-training action MSE;
options after `--` reach evaluation/baselines/train.py.

With several nodes, the repository (or at least runs/ and cache/training) must be on shared storage. Run the --prepare
command once, then the same training command on every node with its own --node-rank.

Results of a large model: runs/<task>/<Model>/<name>/ with run.json, inloop_mse.jsonl, output/ (the upstream trainer's files), best/ and,
after an early stop, early_stop.json. See training/README.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import launchers, paths  # noqa: E402
from training.common import steps as step_rules  # noqa: E402

LARGE = ('gr00t', 'psi_zero', 'fastwam')
SMALL = ('act', 'dp', 'fm_dit', 'flash', 'ode_mlp', 'ode_dit')


def task_specs():
    out = {}
    for path in sorted((paths.ROOT / 'evaluation').glob('*tasks/*/*.yaml')):
        spec = yaml.safe_load(path.read_text(encoding='utf-8'))
        if isinstance(spec, dict):
            out[path.stem] = spec
    return out


def show_list():
    print(f'{"task":<28}{"contract":<20}{"episodes":<10}dataset')
    for task, spec in task_specs().items():
        train = spec.get('train') or {}
        if train.get('dataset'):
            print(f'{task:<28}{str(train.get("contract")):<20}{str(train.get("episodes") or "all"):<10}'
                  f'{train["dataset"]}@{str(train.get("revision"))[:8]}')
    print('\nlarge models:', ', '.join(LARGE), '\nsmall models:', ', '.join(SMALL))


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', action='store_true', help='show the tasks with training data, and the models')
    parser.add_argument('--task', help='task id (evaluation/tasks/<robot>/<task>.yaml), or any name with --data-dir')
    parser.add_argument('--model', choices=LARGE + SMALL)
    parser.add_argument('--name', default='default', help='name of the run')
    parser.add_argument('--prepare', action='store_true', help='only prepare the data, then stop')
    parser.add_argument('--rebuild', action='store_true', help='prepare the data again')
    parser.add_argument('--resume', action='store_true', help='continue the run from its newest full checkpoint')
    parser.add_argument('--dry-run', action='store_true', help='print the settings and the command only')
    data = parser.add_argument_group('data (default: the pinned dataset of the task)')
    data.add_argument('--data-dir', type=Path, help='a LeRobot v2.1 dataset; it is used as it is')
    data.add_argument('--contract', help='column layout (evaluation/baselines/data.py CONTRACTS)')
    data.add_argument('--episodes', help="training episodes, '0:100' = the first 100")
    train = parser.add_argument_group('training (default: training/recipes.yaml)')
    train.add_argument('--steps', type=int)
    train.add_argument('--batch-size', type=int, help='global batch size')
    train.add_argument('--num-workers', type=int, help='data loading processes per GPU')
    train.add_argument('--norm', choices=('native', 'range'), help='FastWAM only: hand / gravity normalization')
    train.add_argument('--no-early-stop', action='store_true')
    cluster = parser.add_argument_group('cluster')
    cluster.add_argument('--nnodes', type=int, default=1)
    cluster.add_argument('--node-rank', type=int, default=0)
    cluster.add_argument('--gpus-per-node', type=int, default=8)
    cluster.add_argument('--master-addr', default='127.0.0.1')
    cluster.add_argument('--master-port', type=int, default=29500)
    parser.add_argument('extra', nargs=argparse.REMAINDER, help='after --: small models only')
    return parser, parser.parse_args(argv)


def small_model(args):
    unsupported = [flag for flag, given in (('--prepare', args.prepare), ('--rebuild', args.rebuild),
                                            ('--contract', args.contract), ('--nnodes', args.nnodes != 1),
                                            ('--num-workers (pass --workers after --)', args.num_workers),
                                            ('--norm (pass it after --)', args.norm)) if given]
    if unsupported:
        raise SystemExit(f'{args.model} is a small model; not available: {", ".join(unsupported)}')
    source, _ = open_source(args)
    warn_near_constant(source)
    cache = paths.CACHE / 'views' / f'{args.task}-{source.contract.name}-{len(source.episodes)}' / 'mse'
    if not args.dry_run:
        from training.common.mse_cache import build
        build(source, cache)
    steps, recipes = args.steps, yaml.safe_load((paths.ROOT / 'training/recipes.yaml').read_text(encoding='utf-8'))
    baseline = ((task_specs().get(args.task) or {}).get('train') or {}).get('baseline') or {}
    base = recipes['small_base_steps'].get(args.model)
    if steps is None and base and baseline.get('policy') != args.model:
        steps = step_rules.scaled_steps(base, source.frames, len(source.episodes))
    command = [sys.executable, paths.ROOT / 'evaluation/train.py', '--task', args.task, '--policy', args.model,
               '--name', args.name]
    if args.data_dir:
        command += ['--data-dir', args.data_dir.resolve(), '--no-fetch']
    for flag, value in (('--episodes', args.episodes), ('--steps', steps), ('--batch-size', args.batch_size)):
        command += [flag, value] if value is not None else []
    extra = ['--inloop-cache', str(cache), *(args.extra[1:] if args.extra[:1] == ['--'] else args.extra)]
    if args.resume:
        extra = [*extra, '--resume']
    command += ['--dry-run'] if args.dry_run else []
    command += ['--', *extra]
    return subprocess.call([str(x) for x in command], cwd=paths.ROOT)


def open_source(args):
    """The dataset to train on: the task's pinned one (downloaded if needed) or --data-dir."""
    from training.common.data import ACTION_GROUPS, Source
    train = (task_specs().get(args.task) or {}).get('train') or {}
    contract = args.contract or train.get('contract')
    if not contract:
        raise SystemExit(f'{args.task}: no contract known; pass --contract (evaluation/baselines/data.py)')
    from evaluation.baselines.data import CONTRACTS
    if contract not in CONTRACTS or CONTRACTS[contract].action_dim not in ACTION_GROUPS:
        raise SystemExit(f'contract {contract!r} is not supported by the large models; known: '
                         f'{", ".join(c for c, v in CONTRACTS.items() if v.action_dim in ACTION_GROUPS)}')
    folder = args.data_dir
    if folder is None:
        if not train.get('dataset'):
            raise SystemExit(f'{args.task}: the task has no public training data; pass --data-dir')
        folder = paths.ROOT / 'data' / args.task
        # evaluation/train.py owns the download, so both entry points share data/<task>
        fetch = [sys.executable, str(paths.ROOT / 'evaluation/train.py'), '--task', args.task, '--fetch-only']
        if args.dry_run:  # the settings only need the episode list and the statistics
            fetch += ['--fetch-pattern', 'meta/*']
        subprocess.run(fetch, check=True, cwd=paths.ROOT)
    episodes = args.episodes or (None if args.data_dir else train.get('episodes'))
    dataset = str(args.data_dir.resolve()) if args.data_dir else f'{train["dataset"]}@{train.get("revision")}'
    return Source(folder, contract, episodes), dataset


def settings(args, source, dataset):
    recipes = yaml.safe_load((paths.ROOT / 'training/recipes.yaml').read_text(encoding='utf-8'))
    recipe = {**recipes['common'], **recipes[args.model]}
    contract = source.contract
    world, batch = args.nnodes * args.gpus_per_node, args.batch_size or recipe['global_batch']
    if batch % world:
        raise SystemExit(f'the global batch {batch} is not divisible by {world} GPUs')
    nodes = recipe['nodes_planner' if contract.action_dim == 82 else 'nodes']
    if (args.nnodes, args.gpus_per_node, batch) != (nodes, recipe['gpus_per_node'], recipe['global_batch']):
        print(f'note: our runs used {nodes} nodes x {recipe["gpus_per_node"]} GPUs x '
              f'{recipe["global_batch"] // (nodes * recipe["gpus_per_node"])} samples; this one uses {args.nnodes} x '
              f'{args.gpus_per_node} x {batch // world}, so it will not draw the same batches')
    norm = args.norm or recipe['norm']
    if norm != recipe['norm'] and args.model != 'fastwam':
        raise SystemExit(f'--norm {norm} is available for fastwam only; {args.model} uses its own normalization')
    total = args.steps or step_rules.scaled_steps(recipe['base_steps'], source.frames, len(source.episodes))
    views = paths.CACHE / 'views' / f'{args.task}-{contract.name}-{len(source.episodes)}'
    run = dict(
        task=args.task, model=args.model, name=args.name, dataset=dataset, contract=contract.name, robot=contract.robot,
        episodes=len(source.episodes), frames=source.frames, cameras=list(source.cameras),
        state_dim=contract.state_dim, action_dim=contract.action_dim, body_dims=contract.body_dims,
        seed=recipe['seed'], aug_seed=recipe['seed'], norm=norm, max_steps=total,
        warmup_steps=max(1, int(total * recipe['warmup_fraction'])), save_steps=step_rules.checkpoint_steps(total),
        per_gpu_batch=batch // world, world=world, num_workers=args.num_workers or recipe['num_workers'],
        eval_every=recipe['eval_every'], eval_batch=recipe['eval_batch'], patience=recipe['patience'],
        early_stop=not args.no_early_stop, upstream=str(paths.upstream(args.model)),
        upstream_commit=paths.LOCK[args.model]['commit'],
        view=str(views / ('groot' if args.model == 'gr00t' else 'merged')), mse_cache=str(views / 'mse'),
        out=str(paths.ROOT / 'runs' / args.task / recipe['family'] / args.name))
    return run, recipe


def warn_near_constant(source):
    """The check every user of the data should do (training/README.md), in two lines."""
    from training.check_data import near_constant
    found = near_constant(source.dataset.root, source.contract, f'0:{len(source.episodes)}')
    if found['state'] or found['action']:
        print(f'NOTE: {len(found["state"])} state and {len(found["action"])} action values hardly change in this data '
              '(range < 0.02), e.g. an idle hand.\n      Read "Idle hands" in training/README.md; details: '
              f'training/check_data.py {source.dataset.root} --contract {source.contract.name}', flush=True)


def main(argv=None):
    parser, args = parse(argv)
    if args.list:
        show_list()
        return 0
    if not args.task or not args.model:
        parser.error('--task and --model are required (or --list)')
    if args.model in SMALL:
        return small_model(args)
    if args.extra:
        parser.error(f'unknown arguments: {" ".join(args.extra)}')
    if not 0 <= args.node_rank < args.nnodes:
        parser.error('--node-rank must be in 0 .. nnodes - 1')

    source, dataset = open_source(args)
    run, recipe = settings(args, source, dataset)
    cluster = {k: getattr(args, k) for k in ('nnodes', 'node_rank', 'gpus_per_node', 'master_addr', 'master_port')}
    out, resume = Path(run['out']), None
    if args.resume:
        resume = launchers.last_checkpoint(args.model, run)
        if resume is None:
            print(f'{out}: no full checkpoint yet, starting from the beginning')
    command = launchers.launch_command(args.model, run, recipe, cluster, resume)
    print(json.dumps(run, indent=2))
    warn_near_constant(source)
    if args.dry_run:
        print('+', shlex.join(command))
        return 0
    if not paths.python(args.model).exists():
        raise SystemExit(f'{args.model} is not installed: python training/install.py {args.model}')

    if args.prepare or (args.nnodes == 1 and (args.rebuild or not launchers.is_prepared(args.model, run))):
        from training.common.mse_cache import build
        launchers.prepare(args.model, source, run, args.rebuild)
        build(source, run['mse_cache'], args.rebuild)
        if args.prepare:
            print(f'prepared: {run["view"]}')
            return 0
    if not launchers.is_prepared(args.model, run):
        raise SystemExit('the data is not prepared; run the same command once with --prepare')
    if args.node_rank == 0:
        if (out / 'early_stop.json').is_file():
            raise SystemExit(f'{out}: this run was finished by the early stop; choose another --name')
        if (out / 'run.json').is_file() and not args.resume:
            raise SystemExit(f'{out} exists; pass --resume to continue it or choose another --name')
        out.mkdir(parents=True, exist_ok=True)
        (out / 'run.json').write_text(json.dumps(dict(run, cluster=cluster, command=command), indent=2) + '\n')
    print('+', shlex.join(command), flush=True)
    limit_open_files()
    return subprocess.call(command, cwd=run['upstream'], env=launchers.environment(args.model, run))


def limit_open_files():
    try:
        import resource
        _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65535, hard) if hard > 0 else 65535, hard))
    except (ImportError, ValueError, OSError):
        pass


if __name__ == '__main__':
    sys.exit(main())
