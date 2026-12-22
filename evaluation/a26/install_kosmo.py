"""Check the A26 scene dependencies (pinned revision of the Kosmo captures) under --dataset-root and write a receipt.

The files are not published: place them under --dataset-root (laid out as the manifest lists them) first.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

LFS_POINTER = b'version https://git-lfs.github.com/spec/v1'


def present(path):
    """A real file: non-empty and not a Git LFS pointer."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    return size > 0 and not (size < 1024 and path.read_bytes().startswith(LFS_POINTER))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('kosmo_sources.json'))
    p.add_argument('--receipt-name',default='receipt.json')
    args = p.parse_args()
    lock = json.loads(args.manifest.read_text())
    root = args.dataset_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        target = root / name
        if not present(target):
            raise ValueError(f'Missing, empty or Git LFS pointer file: {target}')
        return dict(path=name, bytes=target.stat().st_size)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(fetch, lock['files']))
    if Path(args.receipt_name).name!=args.receipt_name:raise ValueError('Receipt name must be a filename')
    (root / args.receipt_name).write_text(json.dumps(dict(repo_id=lock['repo_id'],
        revision=lock['revision'], files=rows), indent=2) + '\n')
    print('Installed', len(rows), 'files', flush=True)


if __name__ == '__main__':
    main()
