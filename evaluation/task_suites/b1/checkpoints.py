"""Fetch or check B1 baseline files without loading a policy. Use the deployment paths of policy_client."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name('checkpoints.json')
G1_LOCK = MANIFEST.parents[2] / 'assets/g1-models.lock.json'
DATA = json.loads(MANIFEST.read_text(encoding='utf-8'))
MODELS = DATA['models']


def verify(folder, model):
    """Large files are pinned by LFS SHA-256. Small files are pinned by Git blob ID."""
    for filename, meta in model['files'].items():
        path = folder/filename
        if not path.is_file() or path.stat().st_size != meta['size']:
            raise ValueError(f'Missing or incomplete B1 checkpoint file: {path}')
        if 'sha256' in meta:
            with path.open('rb') as stream:
                ok = hashlib.file_digest(stream, 'sha256').hexdigest() == meta['sha256']
        else:
            header = f"blob {meta['size']}\0".encode()
            ok = hashlib.sha1(header + path.read_bytes()).hexdigest() == meta['git_blob']
        if not ok:
            raise ValueError(f'B1 checkpoint file differs from {model["revision"]}: {path}')


def rollout_receipt(policy, folder):
    """Verify the inference files installed by g1_model.py, including any shared processor."""
    for group in json.loads(G1_LOCK.read_text(encoding='utf-8'))['families'].values():
        entry = group['tasks'].get('b1')
        if not entry or policy != f"{group['family']}/{entry['name']}":
            continue
        # The older GR00T manifest also includes training state, which is absent
        # from the inference snapshot. Bind the receipt to the deployed revision.
        model = dict(repo=group['repo'], revision=group['revision'],
                     prefix=entry['folder'], files=entry['files'])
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
        existing = {name: info for name, info in model['files'].items() if (folder/name).exists()}
        verify(folder, dict(files=existing))
        missing = [f'{prefix}/{name}' for name in model['files'] if name not in existing]
        if missing:
            snapshot_download(model['repo'], revision=model['revision'], local_dir=download_root, allow_patterns=missing)
    verify(folder, model)
    return dict(repo=model['repo'], revision=model['revision'], prefix=prefix, files=model['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, choices=sorted(MODELS))
    parser.add_argument('--download-root', type=Path, help='omit to verify the configured checkpoint in place')
    args = parser.parse_args()
    print(json.dumps(inspect(args.policy, args.download_root), indent=2))
