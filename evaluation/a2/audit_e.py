"""Verify the 50 realized A2 placements and both saved first policy inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .conditions import SOURCE_TABLE
from .protocol import E_LOCK, cases


def check_start(case, folder):
    init = json.loads((folder/'initialization.json').read_text())
    episode = init['episode']
    spec = E_LOCK['scenes'][case['kind']]
    anchor = np.asarray(spec['table_xy_m'])
    delta = np.r_[anchor,0.] - SOURCE_TABLE
    source = init['run']['a2_source_randomization']
    actual = episode['randomization']
    if (source['scene_id'] != 'eai_room_fridge_001' or actual['scene_id'] != case['kind']
            or not source['seed'] == actual['seed'] == episode['seed'] == case['layout_seed']):
        raise ValueError('Wrong scene or seed')
    transform = init['run']['a2_scene_transform']
    if transform['yaw_deg'] != 0 or transform['assets'] != E_LOCK['repository']:
        raise ValueError('Unexpected transform or source')
    np.testing.assert_allclose(transform['translation_m'], delta, rtol=0., atol=1e-9)
    for a, b, orientation in [(source['robot_start'],actual['robot_start'],'yaw_deg'),
                              (source['free_bodies']['tumbler'],actual['free_bodies']['tumbler'],'rotation_deg')]:
        np.testing.assert_allclose(np.asarray(a['position_m'])+delta,b['position_m'],rtol=0.,atol=1e-9)
        np.testing.assert_allclose(a[orientation], b[orientation], rtol=0., atol=1e-9)
    frame = init['first_frame']
    robot = np.asarray(frame['base_pose_world'][:3])
    cup = np.asarray(frame['object_pose']['objects/tumbler'][:3])
    tray = np.asarray(frame['object_pose']['objects/tray'][:3])
    np.testing.assert_allclose(tray[:2]-anchor, [.125,.235], atol=.001,rtol=0.)
    np.testing.assert_allclose(cup[:2], actual['free_bodies']['tumbler']['position_m'][:2],atol=.001,rtol=0.)
    np.testing.assert_allclose(robot[:2],actual['robot_start']['position_xy_m'],atol=.05,rtol=0.)
    if not (.78 < cup[2] < .81 and .74 < tray[2] < .76 and .70 < robot[2] < .89):
        raise ValueError('Unexpected height at controller handoff')
    edge = np.array([.60,.375])-np.abs(cup[:2]-anchor)-.034
    if min(edge) <= 0:
        raise ValueError('Cup footprint extends beyond the table')
    with np.load(folder/'query_inputs/000000.npz') as q:
        for view in ['ego_view','chest']:
            rgb = np.array(Image.open(folder/f'initial_{view}.png'))
            if rgb.shape != (480,640,3):
                raise ValueError('Invalid initial view')
            np.testing.assert_array_equal(rgb, q[view])
    return dict(case=case['id'], scene=case['kind'], layout_seed=case['layout_seed'],
                policy_seed=case['policy_seed'], desk_xy_m=anchor.tolist(),
                cup_relative_xy_m=(cup[:2]-anchor).tolist(), tray_relative_xy_m=(tray[:2]-anchor).tolist(),
                base_relative_xy_m=(robot[:2]-anchor).tolist(), cup_edge_margin_m=float(min(edge)),
                start_images_match=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    parser.add_argument('--partial',action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.suite/'manifest.json').read_text())
    selected = [c for c in cases() if c['category']=='E']
    if manifest['cases'] != selected or manifest['preflight_only']:
        raise ValueError('Expected the locked 50-trial E suite')
    rows = []
    for case in selected:
        folder = args.suite/case['id']
        if args.partial and not (folder/'query_inputs/000016.npz').exists():
            continue
        rows.append(check_start(case, folder))
    counts = Counter(r['scene'] for r in rows)
    passed = counts == {name:5 for name in E_LOCK['scenes']}
    if not args.partial:
        if not passed:
            raise ValueError('Incomplete trial coverage')
        (args.suite/'placement_audit.json').write_text(json.dumps(dict(
            passed=passed, counts=counts, cases=rows), indent=2)+'\n')
    print(json.dumps(dict(passed=passed, checked=len(rows), counts=counts)))


if __name__ == '__main__':
    main()
