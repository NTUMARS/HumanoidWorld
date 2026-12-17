"""Where the training code keeps its files. Everything here is ignored by Git."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'training/upstream.lock.json').read_text(encoding='utf-8'))
CACHE = Path(os.environ.get('HB_TRAIN_CACHE', ROOT / 'cache/training')).expanduser()
HUB = CACHE / 'hub'  # Hugging Face cache of weights that upstream code looks up by repository name


def upstream(model):
    return ROOT / 'upstream' / LOCK[model]['folder']


def python(model):
    return ROOT / '.venvs' / f'train-{model}' / 'bin/python'


def weights(model):
    return CACHE / 'weights' / model


def installed(model):
    return ROOT / '.venvs' / f'train-{model}' / '.installed.json'
