"""Bind G1 policy receipts to the actual weight bytes, including split safetensors."""
import hashlib
import json
from pathlib import Path
import re


def weight_files(checkpoint):
    root = Path(checkpoint)
    index = root / 'model.safetensors.index.json'
    candidates = [p for p in (root / 'model.pt', root / 'model.safetensors', index) if p.is_file()]
    if len(candidates) > 1:
        raise ValueError(f'Ambiguous checkpoint formats in {root}')
    if not candidates:
        return []
    if candidates[0] != index:
        return candidates
    table = json.loads(index.read_text(encoding='utf-8')).get('weight_map')
    if not isinstance(table, dict) or not table or not all(
            isinstance(n, str) and re.fullmatch(r'[a-zA-Z0-9_-]+\.safetensors', n) for n in table.values()):
        raise ValueError(f'Invalid shard index {index}')
    files = [index] + [root / name for name in sorted(set(table.values()))]
    if not all(p.is_file() and p.stat().st_size for p in files):
        raise ValueError(f'Missing or empty weight shard in {root}')
    return files


def checkpoint_sha256(checkpoint):
    files = weight_files(checkpoint)
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        with path.open('rb') as source:
            hashed = hashlib.file_digest(source, 'sha256')
        if len(files) == 1:
            return hashed.hexdigest()
        digest.update(path.name.encode('ascii') + b'\0' + hashed.digest())
    return digest.hexdigest()
