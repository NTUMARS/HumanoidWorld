"""Install the A12 evaluation inputs of the G1 release: the asset library holds them (pinned revisions; files are only
checked to be present, and archives extracted)."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
DATA_REV = '764beca50b375fa00c1cfde43a31ab6760618a8a'  # the task's evaluation inputs
ACT_REV = '1704ddef0d826617ba958d7408a6580be1b06911'  # humanoid-benchmark/act, a12-parcel-through-bedroom-door/b64/step-005000
CHECKPOINT = ('config.json', 'protocol.json', 'model.pt')
LFS_POINTER = b'version https://git-lfs.github.com/spec/v1'


def present(path):
    """A real file, not a Git LFS pointer."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    return not (size < 1024 and path.read_bytes().startswith(LFS_POINTER))


def verify(path):
    if not present(path) or not path.stat().st_size:
        raise FileNotFoundError(f'Missing A12 input: {path}')
    return path


def verify_checkpoint(folder):
    for name in CHECKPOINT:
        verify(folder / name)


def _target(root, relative):
    target = root / relative
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError(f'Unsafe A12 asset destination: {relative}')
    return target


def _place(target, stream):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        file = Path(tmp) / 'payload'
        with file.open('wb') as out:
            shutil.copyfileobj(stream, out)
        os.replace(file, target)


def _archives(root, check_only):
    cache = root / 'cache/a12'
    for filename, base in [('081_usd.zip', 'cache/task_scenes/usd/081'), ('inputs.zip', '')]:
        with zipfile.ZipFile(cache / filename) as archive:
            for entry in archive.infolist():
                name = entry.filename
                # Shared box manifests ship with G1. Keep their provenance and extra fields.
                if entry.is_dir() or name in ('assets/objects/project/big_box_scan_20261106/asset.json',
                                             'assets/objects/project/small_box_scan_001/asset.json'):
                    continue
                folder = 'cache/a12' if name.startswith('starts/') else base
                target = _target(root, Path(folder) / name)
                if present(target):
                    continue  # an existing file is kept
                if check_only:
                    raise FileNotFoundError(f'Missing A12 input: {target}')
                with archive.open(entry) as stream:
                    _place(target, stream)


def _scans(root, check_only):
    files = json.loads((HERE / 'compiled.json').read_text())
    missing = {}
    for name in files:
        dest = _target(root, name)
        if check_only or present(dest):
            verify(dest)
        else:
            key = Path(name).parts[3].split('_')[1]
            missing.setdefault(key, []).append(name)
    if not missing:
        return
    with tempfile.TemporaryDirectory(dir=root / 'cache/a12') as tmp:
        subprocess.run([sys.executable, str(HERE / 'build_scans.py'), tmp,
                        str(root / 'assets/external/kosmo'), *sorted(missing)],
                       env=dict(os.environ, PXR_WORK_THREAD_LIMIT='1'), check=True)
        for names in missing.values():
            for name in names:
                dest = _target(root, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(verify(Path(tmp) / name), dest)


def install(root, *, check_only=False, offline=False, reuse_from=()):
    """The asset library installs the inputs, the room archive and the checkpoint under cache/a12 and the Kosmo
    captures the scans are compiled from."""
    root = root.resolve()
    for local in ('inputs.zip', '081_usd.zip', *(f'checkpoint/{name}' for name in CHECKPOINT)):
        relative = Path('cache/a12') / local
        dest = _target(root, relative)
        if check_only or present(dest):
            verify(dest)
            continue
        source = next((r / relative for r in reuse_from if present(r / relative)), None)
        if source is None:
            raise FileNotFoundError(f'{relative}: install the asset library (scripts/g1.sh --download)')
        with source.open('rb') as stream:
            _place(dest, stream)
        verify(dest)
    _archives(root, check_only)
    _scans(root, check_only)
    return dict(data=DATA_REV, checkpoint=ACT_REV, controller='standard')  # target/release, the G1 runtime's
