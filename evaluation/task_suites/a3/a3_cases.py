"""Read the frozen A3 generalization cases for the standard evaluation queue.

This module only supplies cases; it does not implement or certify a simulator
runner.  The upstream queue passes ``name`` to the runner so the case id remains
available alongside the scene seed and the policy-specific checkpoint.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import random

from ..room_layouts import variant_for

MANIFEST = Path(__file__).with_name('generalization_20261123.json')
MANIFEST_SHA256 = '50ed4f89836aaeb7e6ea7afb11fdf17e484168db9158256c60ce964cf7bbce01'
COUNTS = {'A': 100, 'B': 50, 'C': 50, 'D': 50, 'E': 50}


def load_cases(path: Path = MANIFEST) -> dict:
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError('A3 generalization manifest differs from the approved fixed-seed snapshot')
    manifest = json.loads(raw)
    cases = manifest['cases']
    if manifest['task'] != 'a3_fridge_open' or manifest['master_seed'] != 42:
        raise ValueError('Unexpected A3 task or master seed')
    if Counter(c['category'] for c in cases) != COUNTS:
        raise ValueError('Unexpected A3 category counts')
    ids = [c['case_id'] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate A3 case id')
    for case in cases:
        case_id = case['case_id']
        expected_seed = int.from_bytes(hashlib.sha256(f'a3:42:{case_id}'.encode()).digest()[:4], 'big') & 0x7fffffff
        if case['scene_seed'] != expected_seed or case['inference_seed'] != 42:
            raise ValueError(f'Unexpected seed for {case_id}')
    for case in cases:
        if case['category'] == 'E':
            case['variant'] = variant_for('A3', case['slot'])
    return manifest


def ordinary_cases(*, count: int = 50) -> list[dict]:
    """Plan reproducible training-range starts, separate from generalization A."""
    result = []
    for repeat in range(1, count + 1):
        case_id = f'normal_{repeat:03d}'
        seed = int.from_bytes(hashlib.sha256(f'a3:42:{case_id}'.encode()).digest()[:4], 'big') & 0x7fffffff
        rng = random.Random(seed)
        result.append({'case_id': case_id, 'category': 'ordinary', 'slot': 0, 'repeat': repeat,
                       'scene_seed': seed, 'inference_seed': 42,
                       'robot_offset': {'x_m': rng.uniform(-.1, .1), 'y_m': rng.uniform(-.1, .1),
                                        'yaw_deg': rng.uniform(-20., 20.)},
                       'variant': {'kind': 'normal'}, 'upper_door_initial_deg': 0, 'duration_s': 30})
    return result


def case_for_id(case_id: str, path: Path = MANIFEST) -> dict:
    # Historical direct replays may still refer to starts 051 through 100.
    for case in ordinary_cases(count=100) + load_cases(path)['cases']:
        if case['case_id'] == case_id:
            return case
    raise KeyError(case_id)


def queue_rows(policy: str, path: Path = MANIFEST, *, suite: str = 'generalization') -> list[str]:
    """Return main's ``policy seed name`` rows, without starting a run."""
    parts = policy.split('/')
    if not parts or any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', p) for p in parts):
        raise ValueError('A policy must contain safe policy/checkpoint path components')
    if suite not in ('ordinary', 'generalization'):
        raise ValueError(f'Unknown suite: {suite}')
    cases = ordinary_cases() if suite == 'ordinary' else load_cases(path)['cases']
    return [f"{policy} {case['scene_seed']} {policy}/{case['case_id']}" for case in cases]
