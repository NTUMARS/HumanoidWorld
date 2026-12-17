"""Regenerate evaluation/assets/kosmo_assets.lock.json from evaluation/assets/groups.yaml and the HF file metadata.

groups.yaml lists, per group, repository paths (globs allowed). A path under ``assets/`` is installed at the same
path in the checkout; any other repository path (e.g. kosmo ``environments/...``) is installed under
``assets/external/kosmo_assets/``. Robot runtime groups (runtime_g1, runtime_h2) come from the runtime manifests and are
only checked for presence here.

Policy checkpoints (evaluation/assets/checkpoints.yaml: <Policy>/<name> -> a folder of a Hugging Face repository)
are pinned in checkpoints.lock.json, each at its repository's current head, installed at checkpoints/<Policy>/<name>/.

    HF_TOKEN=... python evaluation/hb_eval/build_lock.py [--revision SHA]
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ROOT / 'evaluation/assets/groups.yaml'
LOCK = ROOT / 'evaluation/assets/kosmo_assets.lock.json'
CHECKPOINTS = ROOT / 'evaluation/assets/checkpoints.yaml'
CHECKPOINT_LOCK = ROOT / 'evaluation/assets/checkpoints.lock.json'
EXTERNAL = 'assets/external/kosmo_assets/'


def local_path(remote: str, install_as: dict | None = None) -> str:
    if install_as and remote in install_as:
        return install_as[remote]
    return remote if remote.startswith('assets/') else EXTERNAL + remote


def small_file_sha(repo: str, revision: str, name: str, repo_type: str = 'dataset') -> str:
    import hashlib
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, name, repo_type=repo_type, revision=revision, token=os.environ.get('HF_TOKEN'))
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    from huggingface_hub import HfApi
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--revision', default=None, help='pin this commit (default: the current head)')
    args = parser.parse_args()
    spec = yaml.safe_load(GROUPS.read_text())
    repo = spec['repository']
    info = HfApi(token=os.environ.get('HF_TOKEN')).dataset_info(repo, revision=args.revision, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings}
    lock = {'schema_version': 1, 'repository': {'id': repo, 'type': 'dataset', 'revision': info.sha},
            'files': {}, 'groups': {}, 'missing': {}}
    for group, patterns in spec['groups'].items():
        names, missing = set(), []
        for pattern in patterns or []:
            hits = fnmatch.filter(remote, pattern) if any(c in pattern for c in '*?[') else (
                [pattern] if pattern in remote else [])
            if not hits:
                missing.append(pattern)
            names.update(hits)
        for name in sorted(names):
            s = remote[name]
            sha = s.lfs.sha256 if s.lfs else small_file_sha(repo, info.sha, name)  # git-stored text files
            lock['files'][name] = {'local': local_path(name, spec.get('install_as')), 'size_bytes': s.size, 'sha256': sha}
        lock['groups'][group] = sorted(names)
        if missing:
            lock['missing'][group] = missing
    for group in spec.get('runtime_groups', {}):
        manifest = json.loads((ROOT / spec['runtime_groups'][group]).read_text())
        absent = [b['path'] for b in manifest['bundles']
                  if b['path'] not in remote or (remote[b['path']].lfs and remote[b['path']].lfs.sha256 != b['sha256'])]
        if absent:
            lock['missing'][group] = absent
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + '\n')
    print(f'{LOCK}: revision {info.sha}, {len(lock["files"])} files, {len(lock["groups"])} groups, '
          f'missing in {len(lock["missing"])} groups')
    for group, items in lock['missing'].items():
        print(f'  missing [{group}]: {len(items)}: {items[:3]}')
    build_checkpoint_lock()


def build_checkpoint_lock() -> None:
    """checkpoints.lock.json: per checkpoint its repository (id, type, pinned revision) and files (sha256, size)."""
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
        repository = {'id': key[0], 'type': key[1], 'revision': info.sha}
        names = [f"{entry['folder']}/{f}" for f in spec['files'] if f"{entry['folder']}/{f}" in remote]
        if not any(n.endswith('/model.pt') for n in names):
            lock['missing'][f'ckpt:{name}'] = [f"{key[0]}:{entry['folder']}"]
            continue
        group = []
        for n in names:
            s = remote[n]
            sha = s.lfs.sha256 if s.lfs else small_file_sha(key[0], info.sha, n, key[1])
            local = f"checkpoints/{name}/{n.rsplit('/', 1)[1]}"
            lock['files'][local] = {'remote': n, 'repository': repository, 'local': local,
                                    'size_bytes': s.size, 'sha256': sha}
            group.append(local)
        lock['groups'][f'ckpt:{name}'] = sorted(group)
    CHECKPOINT_LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + '\n')
    print(f'{CHECKPOINT_LOCK}: {len(lock["groups"])} checkpoints, missing {sorted(lock["missing"])}')


if __name__ == '__main__':
    import sys
    build_checkpoint_lock() if sys.argv[1:] == ['--checkpoints-only'] else main()
