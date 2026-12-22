"""build_clean_visual.py: the laundry room's picture, the display file of the registered scene `sharpa90_laundry_075`
that task a4 renders (`layout.background_fields: {background_field: visual_clean_usd}`), built from the cleaned
scan (task-scenes `scenes_clean/075`: the washing machines' brand marks painted over). The file is 193 MB and
git-ignored; the asset library installs it (scripts/g1.sh --download). How it was built, from the scan placed at
cache/asset_downloads/task-scenes/scenes_clean/075/075_gaussians.ply (about 1 min, CPU):

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py

The build is the scene's own (`build_scene.py write_visual`: the scan's Gaussians in the scene frame, floor at z = 0,
cropped) with the door Gaussians of washer 3 taken out (`build_washer.py door_gaussians`: the articulated washer's
modelled door stands there), at the floor height and wall angle of the scene's
`assets/scenes/project/sharpa90_laundry_075/build_report.json`. The cleaned scan differs from the first one in the
colours of 54 057 of 3 490 894 splats only (positions, scales, rotations, opacities identical), so the scene's
collision file and washer asset, made from the first scan, stay as they are.

Writes assets/bundles/user/sharpa90_laundry_075/background_clean.usdc and, beside it, background_clean.json (the
source and the splat counts).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
REVISION = 'df5f89e779e163ebe06c60c9d253e745289dfb96'  # of the scan
PLY = 'scenes_clean/075/075_gaussians.ply'
DOWNLOAD = REPO/'cache/asset_downloads/task-scenes'
VISUAL = REPO/'assets/bundles/user/sharpa90_laundry_075/background_clean.usdc'


def check_source(path) -> None:
    if not path.is_file():
        raise SystemExit(f'{path} is missing: place the cleaned scan there first (see this tool\'s docstring)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ensure', action='store_true',
                        help='keep an existing built file (the asset library installs it); build only when missing')
    args = parser.parse_args()
    if args.ensure and VISUAL.is_file():
        print('present:', VISUAL.relative_to(REPO))
        return
    check_source(DOWNLOAD/PLY)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_scene as scene
    import build_washer as washer
    report = json.loads((scene.COLLISION.parent/'build_report.json').read_text())
    floor, deg = report['floor_z_in_delivered_usd_m'], report['wall_deg']
    scene.SOURCE, scene.VISUAL = (DOWNLOAD/PLY).parent, VISUAL
    door = washer.door_gaussians(scene.splats(floor), deg)
    kept = scene.write_visual(floor, without=door)
    out = dict(visual=str(VISUAL.relative_to(REPO)), background_gaussians=kept,
               door_gaussians=int(door.sum()), source=f'task-scenes {PLY}', source_revision=REVISION)
    (VISUAL.parent/'background_clean.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
