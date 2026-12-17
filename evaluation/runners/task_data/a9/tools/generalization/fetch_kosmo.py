"""fetch_kosmo.py [KOSMO_DIR] [ENVIRONMENT ...]: download what a9's E cross-scene cases show, the full captures
(environments/<name>/gaussian.usdz) of hf://datasets/humanoid-benchmark/kosmo_assets at the revision of
evaluation/task_suites/a9/kosmo_placements.json, into KOSMO_DIR (default data/kosmo_assets, where a9_gen_eval.py looks), and compare each
file's SHA-256 with the placement file. Without names: the suite's five, a9_generalization.E_SCENES. --meshes: the
inputs of place_kosmo.py instead (every environment's mesh.usdz and scene.usdc).

    uv run --no-project --with huggingface-hub==1.31.0 --python python3 \\
        evaluation/runners/task_data/a9/tools/generalization/fetch_kosmo.py
"""
import ast
import hashlib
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


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def main():
    from evaluation.hb_eval.hub import snapshot_download
    argv = [a for a in sys.argv[1:] if a != '--meshes']
    root = Path(argv[0]) if argv else REPO/'data/kosmo_assets'
    doc = json.loads(PLACEMENTS.read_text())
    repo = doc['source'].split('datasets/', 1)[1]
    if '--meshes' in sys.argv:
        snapshot_download(repo, repo_type='dataset', revision=doc['revision'], local_dir=root, max_workers=4,
                          allow_patterns=['environments/*/mesh.usdz', 'environments/*/scene.usdc'])
        return print('meshes and scene files in', root)
    names = argv[1:] or suite_scenes()
    missing = [n for n in names if n not in doc['scenes']]
    if missing:
        raise SystemExit(f'no placement for {missing} in {PLACEMENTS.name}')
    have = [n for n in names if (root/doc['scenes'][n]['usd']).is_file()
            and sha256(root/doc['scenes'][n]['usd']) == doc['scenes'][n].get('gaussian_sha256')]
    if len(have) < len(names):  # the pinned captures never change: download only what is missing or differs
        snapshot_download(repo, repo_type='dataset', revision=doc['revision'], local_dir=root, max_workers=4,
                          allow_patterns=[doc['scenes'][n]['usd'] for n in names if n not in have])
    bad = []
    for n in names:
        scene = doc['scenes'][n]
        got = sha256(root/scene['usd'])
        state = 'ok' if got == scene.get('gaussian_sha256') else 'DIFFERS from the placement file'
        bad += [n] if state != 'ok' else []
        print(n, got[:16], (root/scene['usd']).stat().st_size, state, flush=True)
    if bad:
        raise SystemExit(f'{len(bad)} capture(s) differ from {PLACEMENTS.name}: {bad}')
    print(len(names), 'captures in', root)


if __name__ == '__main__':
    main()
