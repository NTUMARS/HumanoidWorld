"""Install A2 scene payloads from the pinned HF asset repository."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--token-file', type=Path)
    p.add_argument('--reuse-from', type=Path, action='append', default=[])
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    if args.token_file:
        os.environ['HF_TOKEN'] = args.token_file.read_text().strip()
    from infra.assets.install_scene_assets import install, load_manifest
    manifest = load_manifest(ROOT/'evaluation/a2/assets.lock.json')
    if manifest['repository']['id'] != 'humanoid-benchmark/kosmo_assets':
        raise ValueError('A2 scene assets must come from the owner kosmo_assets repository')
    result = install(manifest, list(manifest['scenes']), ROOT,
                     check_only=args.check, reuse_roots=tuple(args.reuse_from))
    collection = json.loads((ROOT/'evaluation/a2/collection_assets.json').read_text())
    for record in collection['files']:
        path = ROOT/record['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f"Collection asset mismatch: {record['path']}. Restore it with evaluation.collection_install --task A2.")
    print(json.dumps(dict(repository=manifest['repository'], collection_files=len(collection['files']),
                          **result)), flush=True)


if __name__ == '__main__':
    main()
