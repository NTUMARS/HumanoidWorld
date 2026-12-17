#!/usr/bin/env python3
"""List the state and action values of a dataset that hardly change during training.

    python training/check_data.py data/a8                           # the contract of the task YAML
    python training/check_data.py /path/to/dataset --contract g1_sonic_cmd --episodes 0:100

Only meta/ is read, so it is enough to download that (evaluation/train.py --fetch-only --fetch-pattern "meta/*").
Such a value belongs to a hand the expert did not use, or to a nearly constant gravity component. Min / max or quantile
normalization multiplies it by up to 2 / range. Read "Idle hands" in training/README.md before training on it.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.baselines.data import CONTRACTS  # noqa: E402
from training.common.data import spans  # noqa: E402

THRESHOLD = 0.02


def near_constant(root, contract, episodes=None, threshold=THRESHOLD):
    return {side: [row for row in rows if row['span'] < threshold]
            for side, rows in spans(root, contract, episodes).items()}


def task_training_data(folder):
    """The `train:` block of the task the folder is named after (data/<task>)."""
    import yaml
    for path in (Path(__file__).resolve().parents[1] / 'evaluation').glob(f'*tasks/*/{Path(folder).resolve().name}.yaml'):
        return (yaml.safe_load(path.read_text(encoding='utf-8')) or {}).get('train') or {}
    return {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path, help='LeRobot v2.1 dataset directory')
    parser.add_argument('--contract', choices=sorted(CONTRACTS), help='default: from the task named like the folder')
    parser.add_argument('--episodes', help="training episodes, e.g. '0:100'")
    parser.add_argument('--threshold', type=float, default=THRESHOLD, help='range in raw units (default 0.02)')
    args = parser.parse_args(argv)
    train = {} if args.contract else task_training_data(args.dataset)
    contract = args.contract or train.get('contract')
    if not contract:
        parser.error('pass --contract')
    found = near_constant(args.dataset, contract, args.episodes or train.get('episodes'), args.threshold)
    for side, rows in found.items():
        print(f'\n{side}: {len(rows)} values with a range below {args.threshold:g}')
        if rows:
            print(f'  {"dim":>4}  {"name":<44}{"min":>11}{"max":>11}{"range":>11}{"2 / range":>12}')
        for r in rows:
            scale = f'{2 / r["span"]:.0f}' if r['span'] > 0 else 'constant'
            print(f'  {r["dim"]:>4}  {r["name"]:<44}{r["min"]:>11.5f}{r["max"]:>11.5f}{r["span"]:>11.2e}{scale:>12}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
