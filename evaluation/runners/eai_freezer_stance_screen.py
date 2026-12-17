"""Offline stance screen for the eai freezer task: right hand holds the freezer handle while the door opens,
the left hand reaches a drink in the freezer and brings it out past the held-open door.

Per stance (pelvis x, y, yaw in the fridge frame) and hold angle:
- right hand: grasp the handle tube with the door closed, then stay on the tube as the door turns to the hold angle
  (arm-only IK at a fixed upright waist, natural-posture bias, no cross-body reach);
- left hand: at the hold angle, reach the pregrasp (10 cm back along the fingers), the grasp and an exit point 12 cm in
  front of the fridge, with the forearm and hand at least 7 cm from the door panel and its inner bins;
- body: pelvis at least 0.25 m from the door panel at every angle up to the hold angle and from room obstacles.

Kinematic only: no contact, force, balance or swept-arm collision with the cabinet walls. Fridge geometry comes
from the scene config and the handle CAD; the drink positions are candidates.

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:cache/sim2real:cache/scalebfm_py312 \\
        .venv_sim/bin/python evaluation/runners/eai_freezer_stance_screen.py \\
        --output results/outputs/eai_freezer_stance_screen_<time>
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from humanoid_newton.runtime.project_catalog import asset_file, load_project_task

sys.path.insert(0, str(Path(__file__).parent))
from fridge_door_screen import LEFT_ARM, limit_cross_body, natural_posture, upper_arm_elevation_deg  # noqa: E402
from gs_lab_fridge import read_config  # noqa: E402
from roa_curobo_pick import GRASP_CENTER_H, RIGHT_ARM, ArmIK  # noqa: E402
from roa_curobo_table_reach import ARMS_DOWN  # noqa: E402

# Official INSPIRE hands (MJCF check): fingers along +y_h in both hands; the left hand mirrors the right across its
# x = 0 plane and its base sits 3 cm lower along z_h (thumb and index tips both at -0.030 m z_h relative to the right).
CENTER = {'right': GRASP_CENTER_H, 'left': GRASP_CENTER_H*[-1., 1., 1.]+[0., 0., -.030]}
# Fridge frame (asset.json): +x out of the door front (x = 0), +y towards the hinges, z up from the floor.
HINGE = np.array([-.006, .26])
DOOR_WIDTH, DOOR_INNER_DEPTH = .52, .12  # liner, rim and bins reach about 12 cm behind the door front
TUBE_XY = np.array([.0535, -.294])  # upper handle grip tube axis with the door closed (CAD + mounting)
TUBE_Z = (.96, 1.20)
PELVIS_Z = .793


def cylinder_frame(approach_xy, side, thumb_up):
    """Hand frame for an upright cylinder: fingers (+y_h) along the horizontal approach, spread axis z_h vertical."""
    y = np.r_[approach_xy, 0.]/np.linalg.norm(approach_xy)
    z = np.array([0., 0., 1. if thumb_up else -1.])
    return Rotation.from_matrix(np.column_stack((np.cross(y, z), y, z)))


def hand_target(center, approach_xy, side, thumb_up):
    r = cylinder_frame(approach_xy, side, thumb_up)
    return center - r.apply(CENTER[side]), r


def rotate_about_hinge(point, rotation, theta):
    rz = Rotation.from_euler('z', theta)
    return np.r_[HINGE + rz.apply(np.r_[point[:2]-HINGE, 0.])[:2], point[2]], rz*rotation


def door_segment(theta):
    """The door panel (front plane and the bins behind it) as a 2D segment pair at angle theta."""
    rz = Rotation.from_euler('z', theta)
    front = [HINGE + rz.apply([0., y, 0.])[:2] for y in (0., -DOOR_WIDTH)]
    back = [HINGE + rz.apply([-DOOR_INNER_DEPTH, y, 0.])[:2] for y in (0., -DOOR_WIDTH)]
    return front, back


def segment_distance(p, a, b):
    t = np.clip(np.dot(p-a, b-a)/np.dot(b-a, b-a), 0., 1.)
    return float(np.linalg.norm(p-(a+t*(b-a))))


def door_distance(p, theta):
    (fa, fb), (ba, bb) = door_segment(theta)
    return min(segment_distance(p, fa, fb), segment_distance(p, ba, bb), segment_distance(p, fa, ba),
               segment_distance(p, fb, bb))


def room_obstacles(config, to_local):
    """Footprints (fridge frame, 2D AABB) of room boxes and fixed objects between 0.2 and 1.4 m height."""
    boxes = []
    stage = Usd.Stage.Open(str(asset_file(config['background_asset'], config['collision_field'])))
    for prim in stage.Traverse():
        if prim.GetTypeName() == 'Cube' and prim.GetName().startswith('obstacle_'):
            c, s = np.asarray(prim.GetAttribute('xformOp:translate').Get()), np.asarray(prim.GetAttribute('xformOp:scale').Get())
            if c[2]+s[2]/2 > .2 and c[2]-s[2]/2 < 1.4:
                corners = [c+np.r_[sx, sy, 0.]*s/2 for sx in (-1, 1) for sy in (-1, 1)]
                boxes.append((prim.GetName(), np.array([to_local(p)[:2] for p in corners])))
    for item in config['fixed_objects'][1:]:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
        asset = Usd.Stage.Open(str(asset_file(item['asset_id'], 'newton_usd')))
        box = cache.ComputeWorldBound(asset.GetDefaultPrim()).ComputeAlignedBox()
        lo, hi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
        r = Rotation.from_euler('xyz', item['rotation_deg'], degrees=True)
        corners = [r.apply([x, y, 0.])+item['position_m'] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
        if item['position_m'][2]+lo[2] < 1.4:
            boxes.append((item['name'], np.array([to_local(p)[:2] for p in corners])))
    return [(name, c.min(0), c.max(0)) for name, c in boxes]


def obstacle_distance(p, obstacles):
    return min((float(np.linalg.norm(np.maximum(np.maximum(lo-p, p-hi), 0.))), name) for name, lo, hi in obstacles)


class Arm:
    def __init__(self, mjcf, side, names):
        joints = LEFT_ARM if side == 'left' else RIGHT_ARM
        self.ik, self.side, self.names = ArmIK(mjcf, joints, body=f'{side}_hand_base_link'), side, names
        limit_cross_body(self.ik, side)
        self.posture = {k: v for k, v in natural_posture(side).items() if not k.startswith('waist')}
        self.natural = np.array([self.posture[n] for n in self.ik.joints])

    def solve(self, pelvis, q, p, r, iterations=200):
        q, pe, re = self.ik.solve(pelvis, self.names, q, p, r, iterations=iterations, posture=self.posture)
        idx = [self.names.index(n) for n in self.ik.joints]
        ok = pe < 5e-3 and re < 3e-2 and upper_arm_elevation_deg(self.ik, self.side) >= 30.
        return q, ok, float(np.sum((q[idx]-self.natural)**2))

    def link(self, name):
        return self.ik.body_position(f'{self.side}_{name}')


def screen_stance(arms, names, q0, pelvis_xy, yaw, holds, drinks, obstacles, to_world, local_yaw_offset):
    pelvis_world = to_world(np.r_[pelvis_xy, PELVIS_Z])
    quat = Rotation.from_euler('z', yaw+local_yaw_offset).as_quat()
    pelvis = np.r_[pelvis_world, quat[[3, 0, 1, 2]]]
    w = Rotation.from_euler('z', local_yaw_offset)  # fridge frame -> world rotation
    right, left = arms
    out = {'stance_local': [round(float(pelvis_xy[0]), 3), round(float(pelvis_xy[1]), 3), round(float(np.degrees(yaw)), 1)]}
    best_right = None
    for approach_deg in (30., 60., 90., 120., 150.):  # fingers forward-right around the tube (90: toward -x)
        for thumb_up in (True, False):
            approach = Rotation.from_euler('z', np.radians(approach_deg)).apply([0., 1., 0.])[:2]  # +y: toward the hinge
            p, r = hand_target(np.r_[TUBE_XY, .5*sum(TUBE_Z)], approach, 'right', thumb_up)
            q, ok, cost = right.solve(pelvis, q0.copy(), to_world(p), w*r, iterations=400)
            if not ok:
                continue
            reached, costs = 0., [cost]
            for theta in np.radians(np.arange(5., max(holds)+1., 5.)):
                if door_distance(pelvis_xy, theta) < .25:
                    break
                pt, rt = rotate_about_hinge(p, r, theta)
                q, ok, cost = right.solve(pelvis, q, to_world(pt), w*rt, iterations=80)
                if not ok:
                    break
                reached, costs = float(np.degrees(theta)), costs+[cost]
            if best_right is None or (reached, -np.mean(costs)) > (best_right['reached_deg'], -best_right['cost']):
                best_right = dict(approach_deg=approach_deg, thumb_up=thumb_up, reached_deg=reached, cost=float(np.mean(costs)))
    out['right'] = best_right
    out['left'] = {}
    if best_right is None:
        return out
    for hold in holds:
        if best_right['reached_deg'] < hold:
            continue
        theta = np.radians(hold)
        for drink_name, drink in drinks.items():
            best = None
            for approach_deg in (-165., 180., 165.):  # into the freezer: fingers toward -x
                for thumb_up in (True, False):
                    approach = Rotation.from_euler('z', np.radians(approach_deg)).apply([1., 0., 0.])[:2]
                    p, r = hand_target(drink, approach, 'left', thumb_up)
                    fingers = r.apply([0., 1., 0.])
                    pre = p - .10*fingers
                    exit_ = p + np.r_[.12-drink[0], 0., 0.]  # the drink moved straight out to 12 cm in front
                    q, total, ok_all, door_gap = q0.copy(), 0., True, 9.
                    for target in (pre, p, exit_):
                        q, ok, cost = left.solve(pelvis, q, to_world(target), w*r, iterations=120)
                        if not ok:
                            ok_all = False
                            break
                        total += cost
                        for link in ('wrist_roll_link', 'hand_base_link', 'elbow_link'):
                            pw = left.link(link)
                            pl = w.inv().apply(pw-pelvis_world)+np.r_[pelvis_xy, PELVIS_Z]
                            door_gap = min(door_gap, door_distance(pl[:2], theta))
                    if ok_all and door_gap >= .07 and (best is None or total < best['cost']):
                        best = dict(approach_deg=approach_deg, thumb_up=thumb_up, cost=round(total/3, 3),
                                    door_gap_m=round(door_gap, 3))
            out['left'][f'{hold}deg/{drink_name}'] = best
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', default='eai_room_fridge_001')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--holds-deg', type=float, nargs='+', default=(60., 75., 90.))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = read_config(args.scene)
    fridge = config['fixed_objects'][0]
    position, local_yaw = np.asarray(fridge['position_m']), np.radians(fridge['rotation_deg'][2])
    rot = Rotation.from_euler('z', local_yaw)
    to_world = lambda p: rot.apply(np.asarray(p, float))+position
    to_local = lambda p: rot.inv().apply(np.asarray(p, float)-position)
    author = config['fridge_authoring']
    shelf_top = author['shelves_z'][2]+author['shelf_thickness']/2
    floor_top = author['door_split_height']+author['interior_wall_thickness']/2
    drinks = {}  # grasp centre: 8 cm above the support for a 20 cm bottle on the shelf, 6 cm for a 12 cm one below
    for x in (-.22, -.30):
        for y in (-.15, 0., .15):
            drinks[f'shelf_x{x:+.2f}_y{y:+.2f}'] = np.array([x, y, shelf_top+.08])
            drinks[f'floor_x{x:+.2f}_y{y:+.2f}'] = np.array([x, y, floor_top+.06])
    obstacles = room_obstacles(config, to_local)
    task, _ = load_project_task('household_collection', hand='inspire')
    mjcf = asset_file(task['robot_asset'], task['robot_mjcf_field'])
    from sim2real.config.robots.g1 import G1_CFG
    names = list(G1_CFG.joint_names)
    q0 = np.array([ARMS_DOWN.get(n, 0.) for n in names])
    arms = (Arm(mjcf, 'right', names), Arm(mjcf, 'left', names))
    results, skipped = [], 0
    for px in np.arange(.30, .81, .05):
        for py in np.arange(-.70, .01, .05):
            p = np.array([px, py])
            if door_distance(p, 0.) < .25 or obstacle_distance(p, obstacles)[0] < .25:
                skipped += 1
                continue
            for yaw_deg in (180., 165., 150.):  # facing the fridge (-x), turned toward the hinge side
                if len(results) % 25 == 0:
                    print('progress', len(results), flush=True)
                results.append(screen_stance(arms, names, q0, p, np.radians(yaw_deg), args.holds_deg, drinks,
                                             obstacles, to_world, local_yaw))
    (args.output/'stances.json').write_text(json.dumps(results, indent=1)+'\n')
    summary = {'stances_screened': len(results), 'grid_points_blocked': skipped,
               'right_reached_deg_histogram': {str(h): sum(1 for r in results if r['right'] and r['right']['reached_deg'] >= h)
                                                for h in args.holds_deg}, 'feasible': {}}
    for hold in args.holds_deg:
        for name in drinks:
            key = f'{hold}deg/{name}'
            ok = [r for r in results if r['left'].get(key)]
            ok.sort(key=lambda r: r['right']['cost']+r['left'][key]['cost'])
            summary['feasible'][key] = {'count': len(ok), 'best': ok[0] if ok else None}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=1)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'feasible'}))
    for key, v in summary['feasible'].items():
        best = v['best']
        print(f"{key:32s} feasible stances {v['count']:4d}" + (f"  best {best['stance_local']}" if best else ''))


if __name__ == '__main__':
    main()
