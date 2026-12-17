"""Restore the original, pinned training capture and its two dataset links."""
import argparse,hashlib,json,os,zipfile
from pathlib import Path,PurePosixPath
from .generalization import REPO


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--cache-dir',type=Path,required=True)
    p.add_argument('--token-file',type=Path)
    args=p.parse_args();root=args.dataset_root.resolve();root.mkdir(parents=True,exist_ok=True)
    source=json.loads(Path(__file__).with_name('source008.json').read_text());archive=root/'008_usd.zip'
    if not archive.exists():
        from huggingface_hub import hf_hub_download
        token=args.token_file.read_text().strip() if args.token_file else os.environ.get('HF_TOKEN')
        cached=hf_hub_download(source['repo_id'],source['file'],revision=source['revision'],repo_type='dataset',token=token,cache_dir=str(args.cache_dir))
        archive.symlink_to(Path(cached))
    assert archive.stat().st_size==source['bytes']
    assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==source['sha256']
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            relative=PurePosixPath(item.filename)
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe archive member')
            dest=root/item.filename
            if item.is_dir():continue
            if dest.exists():
                import zlib
                crc=0
                with dest.open('rb') as f:
                    for block in iter(lambda:f.read(1<<20),b''):crc=zlib.crc32(block,crc)
                assert dest.stat().st_size==item.file_size and crc==item.CRC,item.filename
            else:
                if not dest.parent.resolve().is_relative_to(root):raise ValueError('Unsafe archive destination')
                z.extract(item,root)
    for name in ['a26_room008','a26_room008_switchfix_v2']:
        link=REPO/'assets/bundles/user'/name/'source';link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():link.symlink_to(root/'008',target_is_directory=True)
        assert link.resolve()==root/'008',f'Existing source link differs: {link}'
    print('Verified original training capture and links',flush=True)


if __name__=='__main__':main()
