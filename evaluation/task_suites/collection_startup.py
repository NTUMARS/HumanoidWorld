"""Pin each task's observed historical SONIC motion independently of directory order."""
import hashlib
import json
import os
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]


def prepare(task):
    release=json.loads((ROOT/'evaluation/collection_releases.json').read_text())[task]
    motion=release['startup_motion']
    prefix='whole_body_controller/gear_sonic_deploy/reference/example/'+motion+'/'
    files=json.loads((ROOT/'evaluation/collection_startup_files.json').read_text())[motion]
    if not files:
        raise ValueError('Startup reference is not in the main-owned file lock')
    for name,record in files.items():
        file=ROOT/name
        with file.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        if sha!=record['sha256'] or file.stat().st_size!=record['size']:
            raise ValueError('Startup reference differs from the pinned main-owned files')
    directory=ROOT/'cache/collection_startup_reference'/task
    directory.mkdir(parents=True,exist_ok=True)
    link=directory/motion
    if not link.exists():
        target = ROOT / prefix
        if os.environ.get('HB_OFFLINE') == '1':
            target = os.path.relpath(target, directory)
        try:link.symlink_to(target,target_is_directory=True)
        except FileExistsError:pass
    if link.resolve()!=(ROOT/prefix).resolve() or set(p.name for p in directory.iterdir())!={motion}:
        raise ValueError('Startup directory must contain only the pinned original motion')
    return directory,motion


def verify(output,expected):
    log=Path(output)/'controller/sonic/sonic.log'
    found=re.search(r'Started with motion: ([^\n]+) \(paused at frame 0\)',log.read_text(errors='replace'))
    if not found or found[1]!=expected:
        raise ValueError('Actual SONIC startup motion differs from the reference evaluation')
    return dict(expected=expected,observed=found[1],passed=True)
