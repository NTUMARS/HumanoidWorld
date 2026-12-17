"""Install A11 on the in-tree G1 simulator (the standard SONIC controller of the G1 runtime, as every G1 task)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / 'cache/a11'
KOSMO = 'humanoid-benchmark/kosmo_assets'
KOSMO_REV = '3a07308fd4634c9c2a0dfe3f9abeefb9d451983e'
DATA = 'humanoid-benchmark/a11-cabinet-to-window-table'
DATA_REV = '8036f9a8cf3dfa07e14f47b5d18350eab2872606'
ACT = 'humanoid-benchmark/act'
ACT_REV = '042672a9dfd708659735c616fe17208cc0b7e838'
STEP = 'a11-cabinet-to-window-table/b64/step-013000'
SCENES = 'humanoid-benchmark/task-scenes'
SCENE_REV = '0d0cd9906d3f5280b9147da6006f0ffedbe711cf'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Unexpected SHA-256 for {path}')
    return path


def fetch(repo, revision, name):
    from evaluation.hb_eval.hub import hf_hub_download
    return Path(hf_hub_download(repo, name, revision=revision, repo_type='model' if repo == ACT else 'dataset'))


def runtime(check_only=False, reuse_roots=(), offline=False):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from infra.assets import install_runtime_assets as g1

    def download(name, remote, staging):
        return shutil.copyfile(fetch(remote['id'], remote['revision'], name), staging / 'payload')

    manifest = g1.load_manifest(ROOT / 'assets/runtime_distribution.json')
    manifest['repository'].update(id=KOSMO, revision=KOSMO_REV)
    return g1.install(manifest, ROOT, check_only=check_only, download=download,
                      reuse_roots=reuse_roots, offline=offline)


INPUTS = {
    'inputs.zip': 'adaea264b1175614c5172bf50c600018aff0fa08c3f4ee9c3b49bc1a040d6a2c',
    'rooms.zip': '9aec931cd450d54f35a34c714cfc222e59cac36a7b1e336266874461c29f085b',
    'rollouts.csv': '9dbc3670bdef587511d19c30eedce92c662e17150636180f154052f05167f30f',
    'summary.json': '68561e70b70d771ecf4ac55a92d8f75135bc8bec631753e76e28e05eefac61c4',
}
CHECKPOINT = {
    'config.json': 'f538594cb2f7218e3761e921d3357bb931a174c02a1700f6adde1d32857ee243',
    'model.pt': 'a2e9aead73aa9d546d8f66d16e4afb136c6b094d6ba1d56dc100ecc62abfcfdb',
    'protocol.json': 'a2cac47dc9840419b220aafc90843e45663ed32f28804a16138e9241956204a9',
}
PLAN_SHA = '2da760006a10597e05c3cc703f494fa564e3b6fc3f088d6a40b092410c3b00a1'
ROOM_SHA = '97be5a0b4decfd46ec346b4ddbca3da0a94f2b78da68f9fe46f3a79e4c72df4c'
MODEL_SHA = CHECKPOINT['model.pt']

# The pinned task archive predates the CC BY 4.0 metadata in the G1 release.
# For these three registrations the license string is the only changed value.
# Keep the archive pin and the normal byte checks for every other member.
RELEASE_CARTONS = {
    'assets/objects/eval/parcel_a11_larger_carton/asset.json':
        'e2588078b44c96cdc34beedd0ae942ca2311dd688c7db481de10df3586d86164',
    'assets/objects/eval/parcel_a11_smaller_carton/asset.json':
        'a8191f7b0e621209f8b306efc073b8402b2ec40c37213d06ea9b927c271ae337',
    'assets/objects/project/small_box_scan_001_scale_080/asset.json':
        'f93a265b0739cfd8cc91e4bec6e44a61c26fe7e799222124e62d75cd2213aa0b',
}


def _place(root, relative, stream, expected, check_only, *, release_digest=None):
    target = root / relative
    if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Unsafe asset destination: {relative}')
    if target.exists():
        if digest(target) in (expected, release_digest):
            return
        if target.stat().st_size > 200 or f'oid sha256:{expected}'.encode() not in target.read_bytes():
            raise ValueError(f'Existing asset differs, preserving {target}')
    if check_only:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        file = Path(temp) / 'payload'
        with stream() as src, file.open('wb') as out:
            shutil.copyfileobj(src, out)
        os.replace(verify(file, expected), target)


def install(check_only=False):
    """Install pinned inputs and check every extracted member against its archive."""
    files = [
        (SCENES, SCENE_REV, 'scenes/040/040_usd.zip', 'cache/a11/040_usd.zip', ROOM_SHA),
        *((DATA, DATA_REV, f'evaluation/{name}', f'cache/a11/{name}', h) for name, h in INPUTS.items()),
        *((ACT, ACT_REV, f'{STEP}/{name}', f'cache/a11/checkpoint/{name}', h) for name, h in CHECKPOINT.items()),
    ]
    for repo, revision, name, local, h in files:
        _place(ROOT, local, lambda: fetch(repo, revision, name).open('rb'), h, check_only)
    shared = {'assets/objects/project/big_box_scan_20261106/asset.json',
              'assets/objects/project/small_box_scan_001/asset.json'}
    for filename in ('inputs.zip', 'rooms.zip', '040_usd.zip'):
        with zipfile.ZipFile(CACHE / filename) as archive:
            for entry in archive.infolist():
                name = entry.filename
                if entry.is_dir() or name in shared:
                    continue
                if filename == '040_usd.zip':
                    folder = ROOT / 'cache/task_scenes/usd/040'
                else:
                    folder = ROOT if name.startswith('assets/') else CACHE
                with archive.open(entry) as stream:
                    sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                release_digest = RELEASE_CARTONS.get(name) if filename == 'inputs.zip' else None
                _place(folder, name, lambda: archive.open(entry), sha, check_only,
                       release_digest=release_digest)
    from .cases import cases, load_case
    for case in cases():
        load_case(CACHE, case)
    print('A11 verified: 70 recorded starts, 5 rooms, standard G1 controller, ACT step 13000')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Offline verification only')
    parser.add_argument('--reuse-from', type=Path, action='append', default=[])
    parser.add_argument('--runtime-only', action='store_true')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
    print(runtime(args.check, tuple(args.reuse_from), args.offline))
    if not args.runtime_only:
        install(args.check)


if __name__ == '__main__':
    main()
