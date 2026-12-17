"""A4 (the hanging garment taken down from the drying rack) ordinary and five-category evaluation cases: the versioned
table cases_20261213.json (written from evaluation/runners/a4_generalization.py by
evaluation/runners/task_data/a4/tools/generalization/write_suite_cases.py). The runner, evaluation/runners/a4_gen_eval.py --case-id, checks
each case against its pipeline and applies it. Built as a1/cases.py and a9/cases.py."""
from __future__ import annotations

from functools import cache
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name('cases_20261213.json')
PLACEMENTS = Path(__file__).with_name('kosmo_placements.json')
RUNNER = 'evaluation/runners/a4_gen_eval.py'
SCENE = 'sharpa90_laundry_075'
# The scene's files that are not in assets/distribution.json. Git files: the collision, the washer, the garment and the
# rack's one-garment adapter. DISPLAY is built once per checkout from the cleaned scan on Hugging Face
# (evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py); the rack's package comes with install.sh.
DISPLAY = 'assets/bundles/user/sharpa90_laundry_075/background_clean.usdc'
SCENE_FILES = ('assets/scenes/project/sharpa90_laundry_075/asset.json',
               'assets/scenes/project/sharpa90_laundry_075/collision.usda',
               'assets/articulated/project/sharpa90_laundry_washer_001/asset.json',
               'assets/articulated/project/sharpa90_laundry_washer_001/sharpa90_laundry_washer_001.usda',
               'assets/articulated/project/sharpa90_laundry_washer_001/washer_visual.usdc',
               'assets/objects/project/sharpa90_laundry_garment_001/GreenLinen.npz',
               'assets/objects/project/eai_ekrar_hanging_clothes_001/EKRAR_one_garment_rigid.usda')
RACK_ASSET = 'object:project:eai_ekrar_hanging_clothes_001'  # the drying rack (install.sh brings its package)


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
    raise KeyError(f'unknown A4 case: {case_id}')


def kosmo_files(cases):
    """The kosmo_assets files (path relative to the download, sha256, bytes) the selected E cases render."""
    scenes = json.loads(PLACEMENTS.read_text(encoding='utf-8'))['scenes']
    used = sorted({case['variant']['scene'] for case in cases if case['category'] == 'E'})
    return [(scenes[s]['usd'], scenes[s]['gaussian_sha256'], scenes[s]['gaussian_bytes']) for s in used]
