"""Fetch or check B1 baseline files without loading a policy. Use the deployment paths of policy_client."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name('checkpoints.json')
G1_LOCK = MANIFEST.parents[2] / 'assets/g1-models.json'
DATA = json.loads(MANIFEST.read_text(encoding='utf-8'))
MODELS = DATA['models']


def verify(folder, model):
    """Every listed file is present and not empty (the files come from the repository's main branch)."""
    for filename in model['files']:
        path = folder/filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing or empty B1 checkpoint file: {path}')


def rollout_receipt(policy, folder):
    """Verify the inference files installed by g1_model.py, including any shared processor."""
    for group in json.loads(G1_LOCK.read_text(encoding='utf-8'))['families'].values():
        entry = group['tasks'].get('b1')
        if not entry or policy != f"{group['family']}/{entry['name']}":
            continue
        model = dict(repo=group['repo'], prefix=entry['folder'], files=entry['files'])
        verify(folder, model)
        if 'shared' in group:
            shared = group['shared']
            verify(folder.parent / shared['folder'], shared)
            model['shared'] = shared
        return model
    if policy in MODELS:
        model = MODELS[policy]
        verify(folder, model)
        return dict(model, prefix=DATA['prefix'])
    return None  # Keep the ordinary receipt for participant policies.


def inspect(policy, download_root=None):
    model = MODELS[policy]
    prefix = DATA['prefix']
    if download_root is None:
        from evaluation.policy_client import resolve_policy
        folder = Path(resolve_policy(policy)['checkpoint_path'])
    else:
        from evaluation.hb_eval.hub import snapshot_download
        folder = download_root/prefix
        missing = [f'{prefix}/{name}' for name in model['files'] if not (folder/name).exists()]
        if missing:
            snapshot_download(model['repo'], local_dir=download_root, allow_patterns=missing)
    verify(folder, model)
    return dict(repo=model['repo'], prefix=prefix, files=model['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, choices=sorted(MODELS))
    parser.add_argument('--download-root', type=Path, help='omit to verify the configured checkpoint in place')
    args = parser.parse_args()
    print(json.dumps(inspect(args.policy, args.download_root), indent=2))
