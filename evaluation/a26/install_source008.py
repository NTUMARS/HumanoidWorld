"""Extract the original training capture (008_usd.zip, placed under --dataset-root) and make its two dataset links."""
import argparse,json,zipfile
from pathlib import Path,PurePosixPath
from .generalization import REPO


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root',type=Path,required=True)
    args=p.parse_args();root=args.dataset_root.resolve();root.mkdir(parents=True,exist_ok=True)
    archive=root/'008_usd.zip'  # source008.json pins its revision
    if not archive.is_file() or not archive.stat().st_size:raise ValueError(f'Missing training capture: {archive}')
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            relative=PurePosixPath(item.filename)
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe archive member')
            dest=root/item.filename
            if item.is_dir():continue
            if not dest.exists():  # an extracted file is kept as it is
                if not dest.parent.resolve().is_relative_to(root):raise ValueError('Unsafe archive destination')
                z.extract(item,root)
    for name in ['a26_room008','a26_room008_switchfix_v2']:
        link=REPO/'assets/bundles/user'/name/'source';link.parent.mkdir(parents=True,exist_ok=True)
        if not link.exists():link.symlink_to(root/'008',target_is_directory=True)
        assert link.resolve()==root/'008',f'Existing source link differs: {link}'
    print('Installed original training capture and links',flush=True)


if __name__=='__main__':main()
