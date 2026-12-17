"""Fixed B1 cases. The runner checks every variant against the live pipeline before loading a policy."""
from __future__ import annotations

from functools import cache
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name('cases_20261213.json')
PLACEMENTS = Path(__file__).resolve().parents[1]/'a1/kosmo_placements.json'
RUNNER = 'evaluation/runners/b1_gen_eval.py'


@cache
def _table():
    doc = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if len(doc['ordinary']) != 50 or len(doc['generalization']) != 300:
        raise ValueError(f'{MANIFEST}: expected 50 ordinary and 300 generalization cases')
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
    raise KeyError(f'unknown B1 case: {case_id}')


def kosmo_files(cases):
    """The kosmo_assets files (path relative to the download, sha256, bytes) the selected E cases render."""
    scenes = json.loads(PLACEMENTS.read_text(encoding='utf-8'))['scenes']
    used = sorted({case['variant']['scene'] for case in cases if case['category'] == 'E'})
    return [(scenes[s]['usd'], scenes[s]['gaussian_sha256'], scenes[s]['gaussian_bytes']) for s in used]
