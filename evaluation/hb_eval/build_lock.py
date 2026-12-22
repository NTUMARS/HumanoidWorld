"""Regenerate evaluation/assets/checkpoints.json from evaluation/assets/checkpoints.yaml and the Hub file lists.

Policy checkpoints (checkpoints.yaml: <Policy>/<name> -> a folder of a public model repository) are listed in
checkpoints.json (file names only: downloads follow the main branch) and installed at checkpoints/<Policy>/<name>/.

    python evaluation/hb_eval/build_lock.py
"""
from __future__ import annotations

import os
from pathlib import Path
import json

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / 'evaluation/assets/checkpoints.yaml'
CHECKPOINT_LOCK = ROOT / 'evaluation/assets/checkpoints.json'


def build_checkpoint_lock() -> None:
    """checkpoints.json: per checkpoint its repository (id, type) and file names; no revision, size or checksum."""
    from huggingface_hub import HfApi
    spec = yaml.safe_load(CHECKPOINTS.read_text())
    api, heads = HfApi(token=os.environ.get('HF_TOKEN')), {}
    lock = {'schema_version': 1, 'files': {}, 'groups': {}, 'missing': {}}
    for name, entry in spec['checkpoints'].items():
        key = (entry['repo'], entry.get('type', 'model'))
        if key not in heads:
            try:
                heads[key] = api.repo_info(key[0], repo_type=key[1], files_metadata=True)
            except Exception as error:  # no access, or no such repository
                print(f'  {key[0]}: {type(error).__name__}')
                heads[key] = None
        info = heads[key]
        if info is None:
            lock['missing'][f'ckpt:{name}'] = [f"{key[0]}:{entry['folder']} (repository not accessible)"]
            continue
        remote = {s.rfilename: s for s in info.siblings}
        repository = {'id': key[0], 'type': key[1]}
        names = [f"{entry['folder']}/{f}" for f in spec['files'] if f"{entry['folder']}/{f}" in remote]
        if not any(n.endswith('/model.pt') for n in names):
            lock['missing'][f'ckpt:{name}'] = [f"{key[0]}:{entry['folder']}"]
            continue
        group = []
        for n in names:
            local = f"checkpoints/{name}/{n.rsplit('/', 1)[1]}"
            lock['files'][local] = {'remote': n, 'repository': repository, 'local': local}
            group.append(local)
        lock['groups'][f'ckpt:{name}'] = sorted(group)
    CHECKPOINT_LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + '\n')
    print(f'{CHECKPOINT_LOCK}: {len(lock["groups"])} checkpoints, missing {sorted(lock["missing"])}')


if __name__ == '__main__':
    build_checkpoint_lock()  # --checkpoints-only (the former spelling) is accepted and ignored
