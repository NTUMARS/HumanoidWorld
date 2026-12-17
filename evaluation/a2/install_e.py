"""Install the pinned Kosmo E scenes. No source USD is edited."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = Path(__file__).with_name('e_scenes.lock.json')
REPO = 'humanoid-benchmark/kosmo_assets'


def verify(path, record):
    if not path.is_file() or path.stat().st_size != record['size']:
        raise ValueError(f'Missing or incomplete HF asset: {path}')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != record['sha256']:
            raise ValueError(f'HF hash mismatch: {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', required=True, type=Path)
    p.add_argument('--token-file', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    lock = json.loads(LOCK.read_text())
    repo = lock['repository']
    if repo['id'] != REPO or repo['type'] != 'dataset':
        raise ValueError('Unexpected scene repository')
    root = args.dataset_root.resolve()
    token = args.token_file.read_text().strip() if args.token_file else None

    def fetch(item):
        key, record = item
        target = root/key
        if target.is_symlink() and not args.check:  # an older install linked into the user's HF cache
            target.unlink()
        if not target.exists() and not args.check:  # a real file of the checkout, at <dataset root>/<key>
            from evaluation.hb_eval.hub import hf_hub_download
            hf_hub_download(REPO, key, revision=repo['revision'], repo_type='dataset', local_dir=root, token=token)
        verify(target, record)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, lock['files'].items()))
    link = ROOT/'assets/bundles/user/a2_e10/source'
    if not args.check and not link.exists():
        link.parent.mkdir(parents=True,exist_ok=True)
        link.symlink_to(os.path.relpath(root, link.parent),target_is_directory=True)
    if not link.is_symlink() or link.resolve() != root:
        raise ValueError(f'Expected {link} to link to {root}')

    from pxr import Sdf, Usd
    from .placement import physics_layer, floor_bounds
    for name, spec in lock['scenes'].items():
        source = root/'environments'/spec['environment']/'scene.usdc'
        folder = ROOT/'assets/scenes/project'/name
        layer = physics_layer(source)
        z = -float(floor_bounds(Usd.Stage.Open(layer))[1,2])
        if abs(spec['z_offset_m']-z) > 1e-6:
            raise ValueError(f'Floor offset mismatch for {name}')
        collision = folder/'collision_source.usdc'
        if not args.check and not collision.exists():
            if not layer.Export(str(collision)):
                raise RuntimeError(f'Could not build {collision}')
        if Sdf.Layer.FindOrOpen(str(collision)).ExportToString() != layer.ExportToString():
            raise ValueError(f'Collision geometry mismatch for {name}')
    print(json.dumps(dict(repository=repo, files=len(lock['files']), scenes=len(lock['scenes']))))


if __name__ == '__main__':
    main()
