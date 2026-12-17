"""build_clean_visual.py: the laundry room's picture, the display file of the registered scene `sharpa90_laundry_075`
that task a4 renders (`layout.background_fields: {background_field: visual_clean_usd}`), built from the cleaned
scan on Hugging Face (humanoid-benchmark/task-scenes `scenes_clean/075`, published: the washing machines'
brand marks painted over). The file is 193 MB and git-ignored: every checkout builds it once.

    # 1. the scan (237 MB) at the pinned revision, into cache/asset_downloads/task-scenes/ (your HF login reads the
    #    organisation's dataset); the SHA-256 is compared
    uv run --no-project --with huggingface-hub==1.31.0 --python python3 \
      evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py --fetch
    # 2. the display file (about 1 min, CPU)
    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py

The build is the scene's own (`build_scene.py write_visual`: the scan's Gaussians in the scene frame, floor at z = 0,
cropped) with the door Gaussians of washer 3 taken out (`build_washer.py door_gaussians`: the articulated washer's
modelled door stands there), at the floor height and wall angle of the scene's
`assets/scenes/project/sharpa90_laundry_075/build_report.json`. The cleaned scan differs from the first one in the
colours of 54 057 of 3 490 894 splats only (positions, scales, rotations, opacities identical), so the scene's
collision file and washer asset, made from the first scan, stay as they are.

Writes assets/bundles/user/sharpa90_laundry_075/background_clean.usdc and, beside it, background_clean.json (the
source's and the file's SHA-256). `--verify`: only compare an existing file with FILE_SHA256.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
HF_REPO = 'humanoid-benchmark/task-scenes'
REVISION = 'df5f89e779e163ebe06c60c9d253e745289dfb96'
PLY = 'scenes_clean/075/075_gaussians.ply'
PLY_SHA256 = 'c188367c7fc2de342b5c1a3c1e585a2d7fbb0dd93d71af7b71c7559aeb285777'
PLY_BYTES = 237381209
DOWNLOAD = REPO/'cache/asset_downloads/task-scenes'
VISUAL = REPO/'assets/bundles/user/sharpa90_laundry_075/background_clean.usdc'
# the file this tool writes from PLY (the same bytes on every machine: nothing of the machine goes into it)
FILE_SHA256 = 'f6ecfb94115a9b16c5e00db0102ece74dc80bc505d0fc22901ab363c78327eea'


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch() -> Path:
    from evaluation.hb_eval.hub import hf_hub_download
    path = Path(hf_hub_download(HF_REPO, PLY, repo_type='dataset', revision=REVISION, local_dir=DOWNLOAD))
    check_source(path)
    return path


def check_source(path) -> None:
    if not path.is_file():
        raise SystemExit(f'{path} is missing: run this tool with --fetch first (see its docstring)')
    if path.stat().st_size != PLY_BYTES or sha256(path) != PLY_SHA256:
        raise SystemExit(f'{path} is not {HF_REPO} {PLY} at revision {REVISION[:8]} (size or SHA-256 differs)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fetch', action='store_true', help='only download the cleaned scan and compare its SHA-256')
    parser.add_argument('--verify', action='store_true', help='only compare the built file with FILE_SHA256')
    parser.add_argument('--ensure', action='store_true',
                        help='fetch and build only what is missing (an existing built file is kept; the evaluation '
                             'records its SHA-256)')
    args = parser.parse_args()
    if args.ensure:
        if VISUAL.is_file():
            print('present:', VISUAL.relative_to(REPO))
            return
        if not (DOWNLOAD/PLY).is_file():
            fetch()
    if args.fetch:
        print('fetched and verified:', fetch())
        return
    if args.verify:
        found = sha256(VISUAL) if VISUAL.is_file() else None
        print(json.dumps(dict(file=str(VISUAL.relative_to(REPO)), sha256=found, expected=FILE_SHA256)))
        raise SystemExit(0 if found is not None and found == FILE_SHA256 else 1)
    check_source(DOWNLOAD/PLY)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_scene as scene
    import build_washer as washer
    report = json.loads((scene.COLLISION.parent/'build_report.json').read_text())
    floor, deg = report['floor_z_in_delivered_usd_m'], report['wall_deg']
    scene.SOURCE, scene.VISUAL = (DOWNLOAD/PLY).parent, VISUAL
    door = washer.door_gaussians(scene.splats(floor), deg)
    kept = scene.write_visual(floor, without=door)
    out = dict(visual=str(VISUAL.relative_to(REPO)), sha256=sha256(VISUAL), background_gaussians=kept,
               door_gaussians=int(door.sum()), source=f'{HF_REPO} {PLY}', source_revision=REVISION,
               source_sha256=PLY_SHA256)
    (VISUAL.parent/'background_clean.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out))
    if out['sha256'] != FILE_SHA256:  # e.g. another USD library version: the same Gaussians in other bytes
        print(f'NOTICE: the built file differs from the recorded one ({FILE_SHA256[:12]}...); '
              'evaluation_protocol.json records the file used')


if __name__ == '__main__':
    main()
