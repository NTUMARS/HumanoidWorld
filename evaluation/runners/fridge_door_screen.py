"""Offline stance screen for opening the home_001 fridge main door with either hand.

For each candidate stance, solve the arm+waist IK (waist roll/pitch within 10 degrees)
for the pregrasp, the grasp on the vertical handle bar, and the hand carried rigidly
with the door along the hinge arc. Reports how far the door can turn with IK residuals
below tolerance and the minimum door-to-pelvis clearance. Kinematic only: no contact,
force or balance check.
"""
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, load_project_task

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from roa_curobo_pick import APPROACH_BACK_M, GRASP_CENTER_H, RIGHT_ARM, ArmIK  # noqa: E402
from roa_curobo_table_reach import ARMS_DOWN  # noqa: E402

# Measured by home_door_probe.py (native collision meshes, door closed).
HINGE = np.array([3.52, 3.913])
DOOR_EDGE_X, DOOR_FRONT_Y = 4.12, 3.891
BAR_XY = np.array([4.0545, 3.8145])
BAR_Z = (.796, 1.364)  # clear span between the two mounts
CHAIR_XY = (4.0, 2.5)  # dining_chair_1 origin (configs/scenes/home_001.json); keep the left arm clear
LEFT_ARM = [n.replace('right_', 'left_') for n in RIGHT_ARM]


def natural_posture(side):
    """Human-like forward reach at chest height: upright waist, shoulder flexed ~45 deg and slightly
    abducted so the elbow stays off the ribs, elbow flexed ~70 deg (G1 elbow 0 = 90 deg flexion)."""
    out = 1. if side == 'left' else -1.
    return {'waist_yaw_joint': 0., 'waist_roll_joint': 0., 'waist_pitch_joint': 0.,
            f'{side}_shoulder_pitch_joint': -.8, f'{side}_shoulder_roll_joint': .25*out,
            f'{side}_shoulder_yaw_joint': 0., f'{side}_elbow_joint': .4,
            f'{side}_wrist_roll_joint': 0., f'{side}_wrist_pitch_joint': 0., f'{side}_wrist_yaw_joint': 0.}


def elbow_in_torso(ik, side):
    """Elbow position in the torso frame (x forward, y left, z up) for the last ik.set state."""
    rotation = ik.d.xmat[ik.m.body('torso_link').id].reshape(3, 3)
    return rotation.T @ (ik.body_position(f'{side}_elbow_link') - ik.body_position('torso_link'))


def limit_cross_body(ik, side, adduction_rad=.1):
    """Keep the working arm on its own side: shoulder roll may adduct at most `adduction_rad`."""
    i = ik.joints.index(f'{side}_shoulder_roll_joint')
    if side == 'left':
        ik.ranges[i, 0] = max(ik.ranges[i, 0], -adduction_rad)
    else:
        ik.ranges[i, 1] = min(ik.ranges[i, 1], adduction_rad)


def upper_arm_elevation_deg(ik, side):
    """Angle of the upper arm (shoulder to elbow) from the torso's downward axis: ~0-20 deg with the
    elbow tucked at the side, ~40-60 deg for a natural forward reach."""
    rotation = ik.d.xmat[ik.m.body('torso_link').id].reshape(3, 3)
    arm = rotation.T @ (ik.body_position(f'{side}_elbow_link') - ik.body_position(f'{side}_shoulder_pitch_link'))
    return float(np.degrees(np.arccos(np.clip(-arm[2]/np.linalg.norm(arm), -1., 1.))))


def grasp_center(side):
    """The left hand base frame mirrors the right one across its z = 0 plane (MJCF check)."""
    return GRASP_CENTER_H*([1., 1., -1.] if side == 'left' else 1.)


def door_frame(fingers_xy, side='right'):
    """Hand frame for the upright bar: fingers (-y_h) along `fingers_xy`, thumb up.

    The palm (normal -x_h) faces the body midline: left of the reach for the right hand,
    right of it for the left hand, so the fingers curl behind the bar either way.
    """
    up = np.array([0., 0., 1.])
    forward = np.r_[fingers_xy, 0.]/np.linalg.norm(fingers_xy)
    x_h = -np.cross(up, forward) if side == 'right' else np.cross(up, forward)
    z_h = np.cross(x_h, -forward)
    return Rotation.from_matrix(np.column_stack((x_h, -forward, z_h)))


def arc_pose(p, r, theta):
    rz = Rotation.from_euler('z', theta)
    return np.r_[HINGE + rz.apply(np.r_[p[:2] - HINGE, 0.])[:2], p[2]], rz*r


def door_clearance(pelvis_xy, theta):
    """Distance from the pelvis axis to the door panel segment at angle theta."""
    a = np.r_[HINGE[0], DOOR_FRONT_Y]
    b = HINGE + Rotation.from_euler('z', theta).apply([DOOR_EDGE_X - HINGE[0], DOOR_FRONT_Y - HINGE[1], 0.])[:2]
    a = HINGE + Rotation.from_euler('z', theta).apply([0., DOOR_FRONT_Y - HINGE[1], 0.])[:2]
    t = np.clip(np.dot(pelvis_xy - a, b - a)/np.dot(b - a, b - a), 0, 1)
    return float(np.linalg.norm(pelvis_xy - (a + t*(b - a))))


def screen(ik, names, q0, stance, grasp_z, finger_yaw_deg, theta_goal=-1.05, pelvis_z=.793, side='right'):
    x, y, yaw = stance
    pelvis = np.r_[x, y, pelvis_z, Rotation.from_euler('z', yaw, degrees=True).as_quat()[[3, 0, 1, 2]]]
    fingers = Rotation.from_euler('z', 90. + finger_yaw_deg, degrees=True).apply([1., 0., 0.])[:2]
    r0 = door_frame(fingers, side)
    p_grasp = np.r_[BAR_XY, grasp_z] - r0.apply(grasp_center(side))
    p_pre = p_grasp + APPROACH_BACK_M*r0.apply([0., 1., 0.])
    posture = natural_posture(side)
    q = q0.copy()
    for joint, value in posture.items():  # start from the natural reach, not the hanging arm
        q[names.index(joint)] = value
    natural = np.array([posture[n] for n in ik.joints])
    idx = [names.index(n) for n in ik.joints]
    lateral_sign = 1. if side == 'left' else -1.
    out = dict(stance=list(stance), grasp_z=grasp_z, finger_yaw_deg=finger_yaw_deg)
    elbow_lat, cost = [], []
    for name, p in (('pregrasp', p_pre), ('grasp', p_grasp)):
        q, pe, re = ik.solve(pelvis, names, q, p, r0, iterations=300, posture=posture)
        elbow_lat.append(upper_arm_elevation_deg(ik, side))
        cost.append(float(np.sum((q[idx] - natural)**2)))
        out[name] = (round(pe, 4), round(re, 4))
        if pe > 5e-3 or re > 3e-2:
            out['reached_rad'] = 0.
            return out
    reached, clear = 0., door_clearance(pelvis[:2], 0.)
    for theta in np.linspace(0, theta_goal, 43)[1:]:
        p, r = arc_pose(p_grasp, r0, theta)
        q, pe, re = ik.solve(pelvis, names, q, p, r, iterations=80, posture=posture)
        c = door_clearance(pelvis[:2], theta)
        if pe > 1e-2 or re > 5e-2 or c < .22:
            break
        reached, clear = float(theta), min(clear, c)
        elbow_lat.append(upper_arm_elevation_deg(ik, side))
        cost.append(float(np.sum((q[idx] - natural)**2)))
    out.update(reached_rad=round(reached, 3), min_door_clearance_m=round(clear, 3),
               min_upper_arm_elevation_deg=round(min(elbow_lat), 1), posture_cost=round(float(np.mean(cost)), 3),
               waist_deg=np.round(np.degrees(q[[names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]]), 1).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--waist-yaw-deg', type=float, default=30., help='Waist yaw limit used by the IK')
    parser.add_argument('--waist-tilt-deg', type=float, default=6., help='Waist roll/pitch limit used by the screen')
    parser.add_argument('--max-facing-error-deg', type=float, default=60.,
                        help='Handle azimuth on the working hand side, 0..this many degrees from the facing direction')
    parser.add_argument('--max-reach-m', type=float, default=.55, help='Pelvis-to-bar horizontal distance limit')
    parser.add_argument('--hand', choices=('right', 'left'), default='left',
                        help='Handle on the right edge: pull with the left hand from outside the swing')
    parser.add_argument('--theta-goal', type=float, default=-1.05)
    parser.add_argument('--finger-yaws', type=float, nargs='+', default=(-40., -20., 0., 20.),
                        help='Finger direction offsets from the door normal (deg, + toward the hinge)')
    parser.add_argument('--min-elevation-deg', type=float, default=30.,
                        help='Upper arm must be raised at least this much from the torso (tucked elbow ~0-20 deg)')
    args = parser.parse_args()
    task, _ = load_project_task('home_collection', hand='inspire')
    mjcf = asset_file(task['robot_asset'], task['robot_mjcf_field'])
    from sim2real.config.robots.g1 import G1_CFG
    names = list(G1_CFG.joint_names)  # the 29 body joints, same order as the Newton view
    arm = LEFT_ARM if args.hand == 'left' else RIGHT_ARM
    ik = ArmIK(mjcf, ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', *arm], body=f'{args.hand}_hand_base_link')
    ik.ranges[0] = np.clip(ik.ranges[0], -np.radians(args.waist_yaw_deg), np.radians(args.waist_yaw_deg))
    # Leave tracking margin: the executed IK allows 10 degrees of waist roll/pitch.
    ik.ranges[1:3] = np.clip(ik.ranges[1:3], -np.radians(args.waist_tilt_deg), np.radians(args.waist_tilt_deg))
    limit_cross_body(ik, args.hand)
    q0 = np.array([ARMS_DOWN.get(n, 0.) for n in names])
    results = []
    for x in np.arange(3.6, 4.71, .05):
        for y in np.arange(3.0, 3.61, .05):
            to_bar = BAR_XY - [x, y]
            for yaw in np.arange(0., 181., 15.):
                # Handle azimuth from the facing direction (+ = to the robot's left). A person works
                # with the left hand on their own left-front and never reaches across the chest.
                azimuth = (np.degrees(np.arctan2(to_bar[1], to_bar[0])) - yaw + 180) % 360 - 180
                own_side = azimuth if args.hand == 'left' else -azimuth
                if (door_clearance(np.array([x, y]), 0.) < .25 or y > DOOR_FRONT_Y - .3
                        or np.hypot(x - CHAIR_XY[0], y - CHAIR_XY[1]) < .85
                        or not 0. <= own_side <= args.max_facing_error_deg or np.linalg.norm(to_bar) > args.max_reach_m):
                    continue
                for z in (1.0,):
                    for fy in args.finger_yaws:
                        results.append(screen(ik, names, q0, (round(x, 2), round(y, 2), yaw), z, fy,
                                              theta_goal=args.theta_goal, side=args.hand))
    # Among stances reaching the goal, prefer the most natural arm (low posture cost, elbow off the ribs).
    goal = [r for r in results if r['reached_rad'] <= args.theta_goal + .01
            and r.get('min_upper_arm_elevation_deg', 0) >= args.min_elevation_deg]
    goal.sort(key=lambda r: r['posture_cost'])
    rest = sorted((r for r in results if r not in goal), key=lambda r: (r['reached_rad'], r.get('posture_cost', 9)))
    results = goal + rest
    out = REPO_ROOT/f'results/outputs/fridge_door_screen_{args.hand}.json'
    out.write_text(json.dumps(results, indent=1))
    for r in results[:args.top]:
        print(json.dumps(r))
    print('screened', len(results), 'reaching goal:', sum(r['reached_rad'] <= args.theta_goal + .01 for r in results),
          'output', out.relative_to(REPO_ROOT))


if __name__ == '__main__':
    main()
