"""Read-only asset catalog. Paths are relative to this checkout, never cwd."""
import argparse
import json
from pathlib import Path


def inside(root, relative):
    if Path(relative).is_absolute():
        raise ValueError(f'Absolute asset path is forbidden: {relative}')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Asset path escapes root: {relative}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check entrypoint files, not transitive dependencies')
    parser.add_argument('--id', help='Select a registered asset ID')
    args = parser.parse_args()
    asset_root = Path(__file__).resolve().parent
    repo_root = asset_root.parent
    index = json.loads((asset_root / 'index.json').read_text())
    if index['schema_version'] != 1:
        parser.error('Unsupported catalog schema')
    registry = index['assets']
    if args.id and args.id not in registry:
        parser.error(f'Unknown asset ID: {args.id}')
    missing = 0
    for asset_id, relative in registry.items():
        if args.id and asset_id != args.id:
            continue
        manifest = json.loads(inside(asset_root, relative).read_text())
        if manifest['id'] != asset_id:
            raise ValueError(f'Asset ID mismatch: {relative}')
        print(f"{asset_id}: {manifest['status']}")
        for name, entries in manifest['files'].items():
            paths = entries if isinstance(entries, list) else [entries]
            for index, path in enumerate(paths):
                resolved = inside(repo_root, path)
                if args.check:
                    present = resolved.is_file()
                    missing += not present
                    label = f'{name}[{index}]' if isinstance(entries, list) else name
                    print(f"  {'OK' if present else 'MISSING'} {label}: {path}")
    return int(missing > 0)


if __name__ == '__main__':
    raise SystemExit(main())
