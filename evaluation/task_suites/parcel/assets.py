"""Install the pinned A12 evaluation inputs for the G1 release."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
DATA = 'humanoid-benchmark/a12-parcel-through-bedroom-door'
DATA_REV = '764beca50b375fa00c1cfde43a31ab6760618a8a'
ACT = 'humanoid-benchmark/act'
ACT_REV = '1704ddef0d826617ba958d7408a6580be1b06911'
STEP = 'a12-parcel-through-bedroom-door/b64/step-005000'
INPUT_SHA = '73c45243f0de233b91cea18a15e261484db670181eb858f2fa5d578ac90480d9'
MODEL_SHA = '71231fec6fdd1e1b4ebe95cb029ff6f28fdc4cf725149a79241ed07117942b58'
ROOM_SHA = '6f79d98482158ceb31715749e605d978dd92a94129602b98c545a20e1951b4d2'
ROOM_REV = '0d0cd9906d3f5280b9147da6006f0ffedbe711cf'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}')
    return path


CONFIG_SHA = 'e86db6b31911db8beadcb9867a44244f87617bf3cd687fef7b48166a99b2416c'
PROTOCOL_SHA = 'da93e35caee275ba2ca5ed103910d84969a8dea5b2f4150871d5e75c9cdf3f1f'
CHECKPOINT = {'config.json': CONFIG_SHA, 'protocol.json': PROTOCOL_SHA, 'model.pt': MODEL_SHA}


def verify_checkpoint(folder):
    for name, sha in CHECKPOINT.items():
        verify(folder / name, sha)


def _target(root, relative):
    target = root / relative
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError(f'Unsafe A12 asset destination: {relative}')
    return target


def _place(target, stream, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        file = Path(tmp) / 'payload'
        with file.open('wb') as out:
            shutil.copyfileobj(stream, out)
        os.replace(verify(file, expected), target)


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
                with archive.open(entry) as stream:
                    expected = hashlib.file_digest(stream, 'sha256').hexdigest()
                if check_only or target.exists():
                    verify(target, expected)
                else:
                    with archive.open(entry) as stream:
                        _place(target, stream, expected)


def _scans(root, check_only):
    files = json.loads((HERE / 'compiled.json').read_text())
    missing = {}
    for name, sha in files.items():
        dest = _target(root, name)
        if check_only or dest.exists():
            verify(dest, sha)
        else:
            key = Path(name).parts[3].split('_')[1]
            missing.setdefault(key, []).append(name)
    if not missing:
        return
    with tempfile.TemporaryDirectory(dir=root / 'cache/a12') as tmp:
        subprocess.run([sys.executable, str(HERE / 'build_scans.py'), tmp,
                        str(root / 'assets/external/kosmo_assets'), *sorted(missing)],
                       env=dict(os.environ, PXR_WORK_THREAD_LIMIT='1'), check=True)
        for names in missing.values():
            for name in names:
                dest = _target(root, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(verify(Path(tmp) / name, files[name]), dest)


def install(root, *, check_only=False, offline=False, reuse_from=()):
    """The common installer has already verified the G1 runtime and the kosmo_assets group."""
    root = root.resolve()
    files = [
        (DATA, DATA_REV, 'evaluation/inputs.zip', 'inputs.zip', INPUT_SHA),
        ('humanoid-benchmark/task-scenes', ROOM_REV, 'scenes/081/081_usd.zip', '081_usd.zip', ROOM_SHA),
        *((ACT, ACT_REV, f'{STEP}/{name}', f'checkpoint/{name}', sha) for name, sha in CHECKPOINT.items()),
    ]
    for repo, revision, name, local, sha in files:
        relative = Path('cache/a12') / local
        dest = _target(root, relative)
        if check_only or dest.exists():
            verify(dest, sha)
            continue
        source = next((r / relative for r in reuse_from if (r / relative).is_file()
                       and digest(r / relative) == sha), None)
        if source is None:
            if offline:
                raise FileNotFoundError(relative)
            from evaluation.hb_eval.hub import hf_hub_download
            source = Path(hf_hub_download(repo, name, revision=revision,
                                          repo_type='model' if repo == ACT else 'dataset'))
        with source.open('rb') as stream:
            _place(dest, stream, sha)
    _archives(root, check_only)
    _scans(root, check_only)
    return dict(data=DATA_REV, checkpoint=ACT_REV, controller='standard')  # target/release, the G1 runtime's
