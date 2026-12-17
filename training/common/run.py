"""The settings of the current run, passed from training/train.py to the processes it launches.

They travel in one environment variable as JSON, so the launch scripts need no command line of their own next to the
upstream trainer's. The same record is written to <run>/run.json.
"""
from __future__ import annotations

import json
import os

VARIABLE = 'HB_TRAIN_RUN'


def current() -> dict:
    if VARIABLE not in os.environ:
        raise SystemExit('start the training with training/train.py (it passes the run settings to this script)')
    return json.loads(os.environ[VARIABLE])


def rank() -> int:
    return int(os.environ.get('RANK', '0'))


def say(*values):
    if rank() == 0:
        print('[hb]', *values, flush=True)
