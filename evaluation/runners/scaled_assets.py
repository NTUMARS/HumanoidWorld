"""Build registered scale variants once, even across independent evaluation queues."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _digest(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def ensure_variants(root, source, variants, build, *, extra_files=(), prebuilt=False):
    """Publish only complete geometry. A missing or stale stamp forces a clean rebuild."""
    import fcntl

    locks = root / 'cache/locks'
    locks.mkdir(exist_ok=True, parents=True)
    with (locks / f'{source.name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = json.loads((root / 'assets/index.json').read_bytes())['assets']
        source_spec = source / 'asset.json'
        src = json.loads(source_spec.read_bytes())['files']
        keys = ('newton_usd', 'visual_usd')
        inputs = [Path(__file__), Path(build.__code__.co_filename), source_spec]
        inputs.extend(sorted({root / src[k] for k in keys}))
        inputs.extend(source / rel for rel in extra_files)
        fingerprint = _digest(inputs)
        for name, scale in variants.items():
            asset_id = f'object:project:{name}'
            relative = f'objects/project/{name}/asset.json'
            if index.get(asset_id) != relative:
                raise ValueError(f'Expected a registered asset for {name}')
            manifest = root / 'assets' / relative
            registered = json.loads(manifest.read_bytes())
            dest = manifest.parent
            files = {Path(registered['files'][k]).relative_to(dest.relative_to(root)) for k in keys}
            files.update(extra_files)
            if not files or any('..' in p.parts or p.is_absolute() or p.name == 'asset.json' for p in files):
                raise ValueError(f'Unexpected output paths for {name}')
            outputs = [dest / p for p in sorted(files)]
            stamp = locks / f'{name}.sha256'
            previous = stamp.read_bytes() if stamp.is_file() else b''
            if all(p.is_file() and p.stat().st_size for p in outputs):
                if prebuilt and not previous:
                    # A30 ships its stand meshes with the code checkout.
                    continue
                if previous == (fingerprint + _digest([manifest, *outputs])).encode():
                    continue
            # A sibling directory keeps relative USD references valid. Each process
            # edits a new layer, never a file another process could already have scaled.
            with TemporaryDirectory(dir=dest.parent, prefix=f'.{name}-') as tmp:
                staging = Path(tmp)
                meta, summary = build(name, scale, staging)
                for key in ('id', 'geometry', 'physics'):
                    if registered[key] != meta[key]:
                        raise ValueError(f'{manifest}: scaled {key} differs from the registered copy')
                if not all((staging / p).is_file() and (staging / p).stat().st_size for p in files):
                    raise ValueError(f'Incomplete geometry for {name}')
                for p in sorted(files):
                    (dest / p).parent.mkdir(exist_ok=True, parents=True)
                    (staging / p).replace(dest / p)
                stamp.write_bytes((fingerprint + _digest([manifest, *outputs])).encode())
                print(json.dumps(summary), flush=True)
