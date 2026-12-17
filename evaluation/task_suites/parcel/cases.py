"""A12 scene and inference seeds in queue order."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
A12_SCENES = tuple(s['scene'] for s in json.loads((ROOT / 'scenes.json').read_text())['scenes'])


def cases():
    return json.loads((ROOT / 'cases.json').read_text())


def ordinary_cases():
    return [case for case in cases() if case['category'] == 'plain']


def generalization_cases():
    # Interleave rooms within each matched layout. A prefix of 5*k trials
    # then measures the same k starting layouts in all five rooms.
    rows = cases()
    other = [case for case in rows if case['category'] in ('A', 'B', 'C', 'D')]
    rooms = [case for case in rows if case['category'] == 'E']
    return other + sorted(rooms, key=lambda c: (c['layout_seed'], A12_SCENES.index(c['variant'])))
