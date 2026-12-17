"""Restore the pinned HF scene dependencies without copying data.

Supply HF_TOKEN or --token-file; credentials are never written to the receipt.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--token-file', type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('kosmo_sources.json'))
    p.add_argument('--receipt-name',default='receipt.json')
    args = p.parse_args()
    from huggingface_hub import hf_hub_download
    lock = json.loads(args.manifest.read_text())
    token = args.token_file.read_text().strip() if args.token_file else os.environ.get('HF_TOKEN')
    root = args.dataset_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        name = item['path']
        target = root / name
        expected=item['lfs_sha256'] or item.get('sha256')
        if target.is_file() and expected:
            assert target.stat().st_size==item['size'],name
            with target.open('rb') as stream:cached_digest=hashlib.file_digest(stream,'sha256').hexdigest()
            assert cached_digest==expected,name
            return dict(path=name,bytes=item['size'],sha256=cached_digest)
        source = Path(hf_hub_download(lock['repo_id'], name, repo_type='dataset',
            revision=lock['revision'], token=token, cache_dir=str(args.cache_dir)))
        assert source.stat().st_size == item['size'], name
        digest = hashlib.file_digest(source.open('rb'), 'sha256').hexdigest()
        expected=item['lfs_sha256'] or item.get('sha256')
        if expected:
            assert digest == expected, name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and not target.exists():
            target.unlink()
        if not target.exists():
            target.symlink_to(source)
        assert hashlib.file_digest(target.open('rb'), 'sha256').hexdigest() == digest
        print(name, item['size'], flush=True)
        return dict(path=name, bytes=item['size'], sha256=digest)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(fetch, lock['files']))
    if Path(args.receipt_name).name!=args.receipt_name:raise ValueError('Receipt name must be a filename')
    (root / args.receipt_name).write_text(json.dumps(dict(repo_id=lock['repo_id'],
        revision=lock['revision'], files=rows), indent=2) + '\n')
    print('Verified', len(rows), 'pinned files', flush=True)


if __name__ == '__main__':
    main()
