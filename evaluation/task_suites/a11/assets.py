"""Install A11 on the in-tree G1 simulator (the standard SONIC controller of the G1 runtime, as every G1 task)."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / 'cache/a11'
DATA = 'a11-cabinet-to-window-table'  # names of the asset library's mirror (assets/hf/datasets/<name>/<revision>/)
DATA_REV = '8036f9a8cf3dfa07e14f47b5d18350eab2872606'
ACT = 'humanoid-benchmark/act'
ACT_REV = '042672a9dfd708659735c616fe17208cc0b7e838'
STEP = 'a11-cabinet-to-window-table/b64/step-013000'
SCENES = 'task-scenes'
KOSMO_REV = '3a07308fd4634c9c2a0dfe3f9abeefb9d451983e'  # Kosmo rooms of the A11 E suite, as recorded in run receipts
SCENE_REV = '0d0cd9906d3f5280b9147da6006f0ffedbe711cf'


LFS_POINTER = b'version https://git-lfs.github.com/spec/v1'


def present(path):
    """A real file, not a Git LFS pointer."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    return not (size < 1024 and path.read_bytes().startswith(LFS_POINTER))


def verify(path):
    if not present(path) or not path.stat().st_size:
        raise FileNotFoundError(f'Missing A11 input: {path}')
    return path


def fetch(repo, revision, name):
    from evaluation.hb_eval.hub import hf_hub_download
    return Path(hf_hub_download(repo, name, revision=revision, repo_type='model' if repo == ACT else 'dataset'))


def runtime(check_only=False, reuse_roots=(), offline=False):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from infra.assets import install_runtime_assets as g1

    manifest = g1.load_manifest(ROOT / 'assets/runtime_distribution.json')  # archives: from the asset library
    return g1.install(manifest, ROOT, check_only=check_only, reuse_roots=reuse_roots, offline=offline)


INPUTS = ('inputs.zip', 'rooms.zip', 'rollouts.csv', 'summary.json')
CHECKPOINT = ('config.json', 'model.pt', 'protocol.json')


def _place(root, relative, stream, check_only):
    """Keep an existing file (any real file, the release's own copy included); otherwise write the payload."""
    target = root / relative
    if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Unsafe asset destination: {relative}')
    if present(target):
        return
    if check_only:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        file = Path(temp) / 'payload'
        with stream() as src, file.open('wb') as out:
            shutil.copyfileobj(src, out)
        os.replace(file, target)


def install(check_only=False):
    """Install the inputs (pinned revisions) and extract every archive member that is not present yet."""
    files = [
        (SCENES, SCENE_REV, 'scenes/040/040_usd.zip', 'cache/a11/040_usd.zip'),
        *((DATA, DATA_REV, f'evaluation/{name}', f'cache/a11/{name}') for name in INPUTS),
        *((ACT, ACT_REV, f'{STEP}/{name}', f'cache/a11/checkpoint/{name}') for name in CHECKPOINT),
    ]
    for repo, revision, name, local in files:
        _place(ROOT, local, lambda: fetch(repo, revision, name).open('rb'), check_only)
        verify(ROOT / local)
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
                _place(folder, name, lambda: archive.open(entry), check_only)
    from .cases import cases, load_case
    for case in cases():
        load_case(CACHE, case)
    print('A11 installed: 70 recorded starts, 5 rooms, standard G1 controller, ACT step 13000')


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
