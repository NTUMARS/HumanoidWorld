"""A1 (bread into the microwave) ordinary and five-category evaluation cases: the versioned table cases_20261212.json
(written from evaluation/runners/a1_generalization.py by
evaluation/runners/task_data/a1_bread_microwave/tools/generalization/write_suite_cases.py). The runner,
evaluation/runners/a1_gen_eval.py --case-id, checks each case against its pipeline and applies it."""
from __future__ import annotations

from functools import cache
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name('cases_20261212.json')
PLACEMENTS = Path(__file__).with_name('kosmo_placements.json')
RUNNER = 'evaluation/runners/a1_gen_eval.py'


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
    raise KeyError(f'unknown A1 case: {case_id}')


def kosmo_files(cases):
    """The kosmo_assets files (path relative to the download, sha256, bytes) the selected E cases render."""
    scenes = json.loads(PLACEMENTS.read_text(encoding='utf-8'))['scenes']
    used = sorted({case['variant']['scene'] for case in cases if case['category'] == 'E'})
    return [(scenes[s]['usd'], scenes[s]['gaussian_sha256'], scenes[s]['gaussian_bytes']) for s in used]
