"""Fetch the HumanWorld collision layers of the A20 / B5 E rooms, all kosmo_assets rooms.
The E rooms come from the 25 kosmo_assets environments: 003 / 080 / 085 are kosmo 12_003 / 10_080 / 04_085, and
cases E001-E010, E021-E030 use kosmo 03_079 and 11_002 (configs/examples/humanworld_kosmo_e_rooms.json). The kosmo splats draw each room (assets/scenes/project/
humanworld_<id>_<task>_flat/visual.usda); the registered collision layers are derived from each scan's own
collisions.usdc. Use the matching release snapshot first. For archived development trees only, an original scan
can also come from task-scenes. Check the collision file against the source
SHA-256 that derivation.json pins and writes cache/humanworld_scenes/usd/<id>/collisions.usdc. A file already in place
with that hash is kept. Then rebuild the collision layers:
    .venv_sim/bin/python evaluation/runners/fetch_humanworld_collisions.py
    .venv_sim/bin/python evaluation/runners/basket_generalization_scenes.py --collision-only --task all
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_ID = 'humanoid-benchmark/task-scenes'
ROOMS = ('003', '080', '085', '079', '002')
# Where each scan's collisions.usdc with the pinned SHA-256 is published. 085: the task-scenes scenes_clean/085 layer
# (14 triangles fewer than the unpublished original); its derivation.json
# and the A20 / B5 locks pin the collision layers regenerated from it.
SOURCES = {
    '003': ('0d0cd9906d3f5280b9147da6006f0ffedbe711cf', 'scenes/003/003_usd.zip'),
    '080': ('31c65e90a3dbb7ca2103d762297a6809303f0efe', 'scenes_clean/080/080_usd.zip'),
    '085': ('31c65e90a3dbb7ca2103d762297a6809303f0efe', 'scenes_clean/085/085_usd.zip'),
    '079': None,  # The cleaned scan has a different frame from the original task-scenes archive.
    '002': ('31c65e90a3dbb7ca2103d762297a6809303f0efe', 'scenes/002/002_usd.zip'),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def expected(sid):
    recipes = [ROOT / f'assets/scenes/project/humanworld_{sid}_{task}_flat/derivation.json' for task in ('a20', 'b5')]
    if not any(path.is_file() for path in recipes):  # a room not yet authored: its recorded placement source
        return json.loads((ROOT / 'configs/examples/humanworld_kosmo_e_rooms.json').read_text())['rooms'][sid][
            'source_collision_sha256']
    shas = {json.loads(path.read_text())['source_collision_sha256'] for path in recipes}
    if len(shas) != 1:
        raise SystemExit(f'{sid}: the A20 and B5 derivations pin different collision sources')
    return shas.pop()


def main():
    sys.path.insert(0, str(ROOT))
    from evaluation.hb_eval.assets import install_release_file, release_record
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--room', choices=ROOMS, action='append', help='default: all five')
    parser.add_argument('--download-dir', type=Path, default=ROOT / 'cache/asset_downloads/task-scenes')
    args = parser.parse_args()
    for sid in args.room or ROOMS:
        want = expected(sid)
        target = ROOT / f'cache/humanworld_scenes/usd/{sid}/collisions.usdc'
        if target.is_file() and sha256(target) == want:
            print(f'{sid}: using verified {target.relative_to(ROOT)}')
            continue
        relative = target.relative_to(ROOT).as_posix()
        record = release_record(relative)
        if record is not None:
            if record['sha256'] != want:
                raise SystemExit(f'{sid}: the release and collision recipe disagree on {relative}')
            install_release_file(relative, record, root=ROOT, offline=os.environ.get('HB_OFFLINE') == '1')
            print(f'{sid}: verified {relative} from the pinned release')
            continue
        if SOURCES[sid] is None:
            raise SystemExit(f'{sid}: no public collisions.usdc with SHA-256 {want}; place it at {target.relative_to(ROOT)}')
        revision, name = SOURCES[sid]
        from evaluation.hb_eval.hub import hf_hub_download
        archive = Path(hf_hub_download(REPO_ID, name, repo_type='dataset', revision=revision,
                                       local_dir=args.download_dir, token=os.environ.get('HF_TOKEN')))
        with zipfile.ZipFile(archive) as bundle:
            member = f'{sid}/collisions.usdc'
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = target.with_suffix('.part')
            with bundle.open(member) as source, open(staged, 'wb') as sink:
                shutil.copyfileobj(source, sink, 1 << 22)
        got = sha256(staged)
        if got != want:
            staged.unlink()
            raise SystemExit(f'{sid}: {REPO_ID}@{revision[:8]} {name}:{member} has SHA-256 {got}, the derivation pins {want}')
        staged.replace(target)
        print(f'{sid}: wrote verified {target.relative_to(ROOT)} from {REPO_ID}@{revision[:8]}')


if __name__ == '__main__':
    main()
