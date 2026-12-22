"""Install the Kosmo E scenes (pinned revision) from the asset library. No source USD is edited.

The scenes reference their objects at ../../objects/ (the asset library's layout); the pinned Kosmo
revision stores them under assets/, so objects/<name> is taken from assets/<name>."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = Path(__file__).with_name('e_scenes.lock.json')
REPO = 'kosmo'  # the asset library's name of the Kosmo captures


LFS_POINTER = b'version https://git-lfs.github.com/spec/v1'


def verify(path):
    if (not path.is_file() or not path.stat().st_size
            or (path.stat().st_size < 1024 and path.read_bytes().startswith(LFS_POINTER))):
        raise ValueError(f'Missing HF asset: {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', required=True, type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    lock = json.loads(LOCK.read_text())
    repo = lock['repository']
    if repo['id'] != REPO or repo['type'] != 'dataset':
        raise ValueError('Unexpected scene repository')
    root = args.dataset_root.resolve()

    def fetch(key):
        target = root/key
        if target.is_symlink() and not args.check:  # an older install linked into the user's HF cache
            target.unlink()
        if not target.exists() and not args.check:  # a real file of the checkout, at <dataset root>/<key>
            from evaluation.hb_eval.hub import hf_hub_download
            remote = 'assets/' + key[len('objects/'):] if key.startswith('objects/') else key
            fetched = hf_hub_download(REPO, remote, revision=repo['revision'], repo_type='dataset', local_dir=root)
            if remote != key:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(fetched, target)
        verify(target)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, lock['files']))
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
