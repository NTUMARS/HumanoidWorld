"""C6 (the tea bottle fetched from the bathroom through its ajar door to the dining table) ordinary and generalization
evaluation cases (A-D, without cross-scene E): the versioned table cases_20261215.json (written from
evaluation/runners/c6_generalization.py by evaluation/runners/task_data/c6/tools/generalization/write_suite_cases.py). The runner,
evaluation/runners/c6_gen_eval.py --case-id, checks each case against its pipeline and applies it. Built as a9/cases.py."""
from __future__ import annotations

from collections import Counter
from functools import cache
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name('cases_20261215.json')
RUNNER = 'evaluation/runners/c6_gen_eval.py'
BOTTLE_ASSET = 'object:project:square_tea_bottle_500ml_001'  # C scales it at run time (assets/scaled_usd.py)
DOOR_ASSET = 'articulated:project:kosmo_home_bathroom_door_001'
SCENE_ASSET = 'scene:project:kosmo_home_crossroom_001'


@cache
def _table():
    doc = json.loads(MANIFEST.read_text(encoding='utf-8'))
    ordinary, generalization = doc['ordinary'], doc['generalization']
    if doc['task'] != 'C6' or doc['duration_s'] != 120:
        raise ValueError(f'{MANIFEST}: expected the 120-second C6 protocol')
    if len(ordinary) != 50 or any(c['category'] != 'ordinary' for c in ordinary):
        raise ValueError(f'{MANIFEST}: expected 50 ordinary cases')
    if Counter(c['category'] for c in generalization) != dict(A=100, B=50, C=50, D=50):
        raise ValueError(f'{MANIFEST}: expected 100 A and 50 each of B, C and D')
    cases = ordinary + generalization
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError(f'{MANIFEST}: duplicate case ID')
    # Inference seeds use the row index in this exact order.
    if [c['scene_seed'] for c in cases] != [*range(180000, 180050), *range(190000, 190250)]:
        raise ValueError(f'{MANIFEST}: unexpected scene seed or row order')
    return doc


def _cases(key):
    doc = _table()
    return [dict(case, duration_s=doc['duration_s']) for case in doc[key]]


def ordinary_cases():
    return _cases('ordinary')


def generalization_cases():
    return _cases('generalization')


def case_by_id(case_id):
    for case in ordinary_cases() + generalization_cases():
        if case['case_id'] == case_id:
            return case
    raise KeyError(f'unknown C6 case: {case_id}')
