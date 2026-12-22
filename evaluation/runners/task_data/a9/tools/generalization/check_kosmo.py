"""check_kosmo.py [KOSMO_DIR] [ENVIRONMENT ...]: check that the captures a9's E cross-scene cases show
(environments/<name>/gaussian.usdz at the revision of evaluation/task_suites/a9/kosmo_placements.json) are in KOSMO_DIR
(default assets/external/kosmo, where the asset library installs them: scripts/g1.sh --download). Without names: the
suite's five, a9_generalization.E_SCENES.

    .venv_sim/bin/python evaluation/runners/task_data/a9/tools/generalization/check_kosmo.py
"""
import ast
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[6]
PLACEMENTS = REPO/'evaluation/task_suites/a9/kosmo_placements.json'
SUITE = REPO/'evaluation/runners/a9_generalization.py'


def suite_scenes():
    """E_SCENES of a9_generalization.py, read without importing it (it needs the simulation environment)."""
    for node in ast.parse(SUITE.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'E_SCENES' for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise SystemExit(f'E_SCENES not found in {SUITE}')


def main():
    argv = sys.argv[1:]
    root = Path(argv[0]) if argv else REPO/'assets/external/kosmo'
    doc = json.loads(PLACEMENTS.read_text())
    names = argv[1:] or suite_scenes()
    missing = [n for n in names if n not in doc['scenes']]
    if missing:
        raise SystemExit(f'no placement for {missing} in {PLACEMENTS.name}')
    bad = [n for n in names if not (root/doc['scenes'][n]['usd']).is_file()]
    for n in names:
        if n not in bad:
            print(n, (root/doc['scenes'][n]['usd']).stat().st_size, flush=True)
    if bad:
        raise SystemExit(f'{len(bad)} capture(s) missing in {root}: {bad} (install the asset library: '
                         'scripts/g1.sh --download)')
    print(len(names), 'captures in', root)


if __name__ == '__main__':
    main()
