"""Bind a parcel start snapshot to the fixed case and its ACT checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


FILES = (
    'start.json',
    'hands_at_start.json',
    'training_start_native.json',
    'training_start_native.npz',
    'native_ctrl.npy',
    'initial_observation_buffers.npz',
    'sonic_history.bin',
)
MANIFEST = 'policy_start.json'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


POLICY_KEYS = ('policy', 'checkpoint_sha256')  # the reference model the start was recorded with


def checkpoint_sha256(checkpoint):
    from ..checkpoint_files import checkpoint_sha256 as digest
    return digest(checkpoint)


def load(path, binding):
    """The case's start snapshot. The case fields must match; the policy fields only for the reference policy (the
    start is the same simulator state for every policy evaluated on the case)."""
    manifest = json.loads((path / MANIFEST).read_text())
    recorded = manifest['binding']
    reference = binding.get('policy') == recorded.get('policy')
    keys = set(recorded) | set(binding)
    if not reference:
        keys -= set(POLICY_KEYS)
    if manifest['schema_version'] != 1 or any(recorded.get(k) != binding.get(k) for k in keys):
        raise ValueError('Parcel policy start does not match this case, layout, or checkpoint')
    for name in FILES:
        if manifest['files'][name] != sha256(path / name):
            raise ValueError(f'Parcel policy start checksum differs for {name}')
    return manifest
