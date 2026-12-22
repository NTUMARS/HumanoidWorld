"""Check the A2 scene payloads (evaluation/a2/assets.lock.json), which the asset library installs."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reuse-from', type=Path, action='append', default=[])
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    from infra.assets.install_scene_assets import install, load_manifest
    manifest = load_manifest(ROOT/'evaluation/a2/assets.lock.json')
    result = install(manifest, list(manifest['scenes']), ROOT,
                     check_only=args.check, reuse_roots=tuple(args.reuse_from))
    collection = json.loads((ROOT/'evaluation/a2/collection_assets.json').read_text())
    for name in collection['files']:
        path = ROOT/name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing collection asset: {name}. Restore it with evaluation.collection_install --task A2.")
    print(json.dumps(dict(collection_files=len(collection['files']),
                          **result)), flush=True)


if __name__ == '__main__':
    main()
