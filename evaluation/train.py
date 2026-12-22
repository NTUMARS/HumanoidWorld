"""Download a task's expert data and train a baseline policy on it, ready for evaluation/run.py.

    # 1. the task's expert dataset (LeRobot v2.1, the folder of ntumars/HumanoidWorld named in the task YAML's `train:`
    #    block) into data/<task>/
    .venvs/baselines/bin/python evaluation/train.py --task b17 --fetch-only
    # 2. train one of the baselines (act, dp, fm_dit, flash, ode_mlp, ode_dit) under a name of your choice
    .venvs/baselines/bin/python evaluation/train.py --task b17 --policy act --name my_act --gpu 0
    # 3. evaluate it: the checkpoint is registered as <Family>/<name> (checkpoints/<Family>/<name>)
    .venv_sim/bin/python evaluation/run.py --task b17 --policy ACT/my_act

The run writes runs/<task>/<Family>/<name>/ (run.json, train_log.jsonl, checkpoints/step-NNNNNN/, checkpoints/final)
and links checkpoints/<Family>/<name> to its final checkpoint. Without --steps / --batch-size / --seed the default
policy's recipe (`train.baseline`) is used when --policy is the baseline's, else evaluation/baselines/train.py's
protocol defaults. Arguments after `--` go to evaluation/baselines/train.py unchanged (its --help lists them).
The same training with the in-training action MSE, and the large models: training/train.py (training/README.md).
Your own model: train it with your code on the same data (the format, and what to know about idle
hands: evaluation/README.md#training-data), write an
adapter (scripts/new_policy.sh <Name>) and evaluate it with --policy <Name>/<checkpoint>.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
FAMILY = {'act': 'ACT', 'dp': 'DP', 'fm_dit': 'FMDiT', 'flash': 'FLASH', 'ode_mlp': 'ODEMLP', 'ode_dit': 'ODEDiT'}


def task_spec(task):
    known = {p.stem: p for p in (ROOT / 'evaluation').glob('*tasks/*/*.yaml')}  # tasks/ and internal_tasks/ (A26)
    if task not in known:
        raise SystemExit(f'unknown task {task!r}; one of: {", ".join(sorted(known))}')
    return yaml.safe_load(known[task].read_text())


def fetch(train, data_dir, dry_run, patterns=None):
    """The task's folder of the public dataset (its main branch) into data_dir; files already there are kept.

    The marker data_dir/.hb_dataset records what was fetched and the dataset commit it came from."""
    import os
    import shutil
    source = f'{train["dataset"]}:{train["folder"]}'
    want = source + (f' {" ".join(sorted(patterns))}' if patterns else '')
    marker = data_dir / '.hb_dataset'
    done = marker.read_text().split('\n') if marker.is_file() else []
    if any(line.rsplit('@', 1)[0] in (want, source) for line in done if line):  # a full download covers any subset
        print(f'{data_dir}: {want} already fetched', flush=True)
        return
    print(f'fetch {want} -> {data_dir}', flush=True)
    if dry_run:
        return
    from huggingface_hub import HfApi, snapshot_download  # public: no login needed
    revision = HfApi().dataset_info(train['dataset']).sha  # one consistent snapshot of main, recorded below
    folder = train['folder'].strip('/')
    staging = data_dir.parent / f'.{data_dir.name}.download'
    snapshot_download(train['dataset'], repo_type='dataset', revision=revision, local_dir=staging,
                      allow_patterns=[f'{folder}/{p}' for p in patterns] if patterns else [f'{folder}/*'])
    for path in sorted((staging / folder).rglob('*')):
        if path.is_file():
            target = data_dir / path.relative_to(staging / folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
    shutil.rmtree(staging, ignore_errors=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text('\n'.join([*[d for d in done if d], f'{want}@{revision}']) + '\n')


def dataset_id(train, data_dir):
    """<repo>:<folder>@<commit> as fetched (recorded in config.json and protocol.json of the checkpoints)."""
    marker = data_dir / '.hb_dataset'
    source = f'{train["dataset"]}:{train["folder"]}'
    lines = [x for x in (marker.read_text().split('\n') if marker.is_file() else []) if x]
    full = [x for x in lines if x.rsplit('@', 1)[0] == source]
    return (full or lines or [source])[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, help='task id (evaluation/tasks/<robot>/<task>.yaml)')
    p.add_argument('--policy', choices=sorted(FAMILY), help='baseline to train')
    p.add_argument('--name', help='checkpoint name; evaluate with --policy <Family>/<name>')
    p.add_argument('--data-dir', type=Path, help='the dataset (default data/<task>)')
    p.add_argument('--fetch-only', action='store_true', help='download the dataset and stop')
    p.add_argument('--fetch-pattern', action='append', default=[],
                   help='download only matching files (e.g. "meta/*"); repeatable; default the whole dataset')
    p.add_argument('--no-fetch', action='store_true', help='use --data-dir as it is (e.g. your own recordings)')
    p.add_argument('--episodes', help="episodes, e.g. '0:100' (default: the task's)")
    p.add_argument('--steps', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--gpu', default='0', help='CUDA device index')
    p.add_argument('--dry-run', action='store_true', help='print the commands only')
    p.add_argument('train_args', nargs=argparse.REMAINDER, help='after --: passed to evaluation/baselines/train.py')
    args = p.parse_args()

    spec = task_spec(args.task)
    train = spec.get('train')
    if not train or not train.get('folder'):
        raise SystemExit(f'{args.task}: no public training data' + (f' ({train["note"]})' if train and train.get('note') else ' (the task YAML has no train: block)'))
    data_dir = (args.data_dir or ROOT / 'data' / args.task).resolve()
    if not args.no_fetch:  # fetch() skips what its marker records (a later --fetch-pattern still downloads)
        fetch(train, data_dir, args.dry_run, args.fetch_pattern)
    if args.fetch_only:
        return 0
    if not args.policy or not args.name:
        p.error('--policy and --name are required to train (or pass --fetch-only)')
    if not train.get('contract'):
        raise SystemExit(f'{args.task}: no baselines/data.py contract maps this dataset yet ({train.get("note", "")})')

    baseline = train.get('baseline') or {}
    recipe = baseline if baseline.get('policy') == args.policy else {}
    family = FAMILY[args.policy]
    out = ROOT / 'runs' / args.task / family / args.name
    cmd = [sys.executable, '-I', str(ROOT / 'evaluation/baselines/train.py'), '--policy', args.policy,
           '--contract', train['contract'], '--dataset', str(data_dir), '--out', str(out),
           '--cache-dir', str(ROOT / 'cache/train_frames'), '--device', 'cuda:0', '--allow-dirty-tree']
    marker = data_dir / '.hb_dataset'  # written by fetch(); your own recordings have none
    if args.no_fetch and not marker.is_file():
        cmd += ['--dataset-id', f'local/{data_dir.name}']
    else:
        cmd += ['--dataset-id', dataset_id(train, data_dir)]
    episodes = args.episodes or train.get('episodes')
    if episodes:
        cmd += ['--episodes', str(episodes)]
    for flag, value in (('--steps', args.steps or recipe.get('steps')),
                        ('--batch-size', args.batch_size or recipe.get('batch_size')),
                        ('--seed', args.seed if args.seed is not None else recipe.get('seed'))):
        if value is not None:
            cmd += [flag, str(value)]
    extra = args.train_args[1:] if args.train_args[:1] == ['--'] else args.train_args
    # train.py refuses settings that differ from the baselines' protocol recipe unless the difference is recorded;
    # here they are the user's (or the task baseline's) choices, recorded as such in run.json / config.json
    if not any(a.split('=')[0] in ('--inloop-cache',) for a in extra):
        cmd += ['--allow-no-inloop']  # training/train.py prepares the in-training action MSE and passes --inloop-cache
    chosen = ' '.join(cmd[cmd.index('--out') + 2:] + extra)
    cmd += ['--protocol-exception', f'evaluation/train.py run (task {args.task}): {chosen}'] + extra
    print('+', shlex.join(cmd), flush=True)
    link = ROOT / 'checkpoints' / family / args.name
    print(f'then: {link} -> {out}/checkpoints/final;  evaluate: .venv_sim/bin/python evaluation/run.py '
          f'--task {args.task} --policy {family}/{args.name}', flush=True)
    if args.dry_run:
        return 0
    if link.exists() or link.is_symlink():
        raise SystemExit(f'{link} exists: choose another --name')
    status = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu))
    if status:
        return status
    final = out / 'checkpoints/final'
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(final.resolve(), link.parent))
    print(f'registered {family}/{args.name} -> {final.resolve()}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
