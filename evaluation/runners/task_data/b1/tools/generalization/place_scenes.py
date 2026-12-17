"""Prepare and verify the five B1 E rooms. No scene search or model server is required."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT/'evaluation/runners'))
import b1_generalization as gen


def prepare(directory, download):
    manifest = gen.kosmo_manifest()
    if download and not all((Path(directory)/v['usd']).is_file() for v in manifest.values()):
        from evaluation.hb_eval.hub import snapshot_download
        snapshot_download('humanoid-benchmark/kosmo_assets', repo_type='dataset', revision=gen.KOSMO_REVISION,
                          local_dir=directory, allow_patterns=[v['usd'] for v in manifest.values()])
    scenes = {name: gen.kosmo_scene(name, directory) for name in gen.E_SCENES}
    seeds = {str(gen.SUITE_FIRST+i): params['scene'] for i, (category, _, params) in enumerate(gen.PIPELINE)
             if category == 'E'}
    if len(scenes) != 5 or Counter(seeds.values()) != {k: 10 for k in scenes}:
        raise ValueError('Expected five rooms and ten seeds per room')
    return dict(revision=gen.KOSMO_REVISION, scenes=scenes, seeds=seeds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path, help='kosmo_assets root, also used as HB_KOSMO_ASSETS_DIR')
    p.add_argument('--download', action='store_true', help='download only the five pinned Gaussian archives')
    p.add_argument('--receipt', type=Path)
    args = p.parse_args()
    record = prepare(args.directory, args.download)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(Counter(record['seeds'].values()), indent=2))


if __name__ == '__main__':
    main()
