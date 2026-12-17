"""Read-only release checks shared by the live task and recorded-state screening.

The destination is the box centre's plane normal to the initial cart heading.
The box stays beside the lane: Euclidean centre distance is reported separately
and is not confused with longitudinal alignment. No simulation state is changed.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.expert.hands import OPEN_TOLERANCE_RAD


RELEASE_STAGES = ('release_unload', 'release_open', 'release_withdraw', 'released')
HAND_GROUPS = tuple(f'{side}_{part}' for side in ('left', 'right')
                    for part in ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm'))


def release_sample(*, time_s, stage, cart_pose, box_position, hand_commands,
                   hand_q_rad, mean_force_n, arm_force_active):
    """Copy measured inputs; the caller supplies native angles, not target angles."""
    return dict(time_s=float(time_s), stage=stage,
        cart_pose=np.asarray(cart_pose, float).tolist(),
        box_position=np.asarray(box_position, float).tolist(),
        hand_commands={s:np.asarray(v, float).tolist() for s,v in hand_commands.items()},
        hand_q_rad={s:np.asarray(v, float).tolist() for s,v in hand_q_rad.items()},
        mean_force_n=dict(mean_force_n or {}), arm_force_active=bool(arm_force_active))


def check_release(samples, initial_cart_pose, success):
    """Check first opening and actual release, independently of expert completion.

    Samples cover consecutive control periods. Opening is inferred from changed
    hand commands after pushing, then confirmed using measured finger angles and
    zero applied hand/cart force. The pre-command pose and the entire release
    interval must already meet the existing task destination/stop tolerances.
    """
    initial = np.asarray(initial_cart_pose, float)
    forward = Rotation.from_quat(initial[3:]).apply([1., 0., 0.])
    checks = dict(release_sequence=False, measured_open_and_contact_free=False,
                  no_contact_after_release=False, arm_force_removed=False,
                  release_at_box=False)
    report = dict(passed=False, checks=checks, opening=None, released=None,
        tolerances=dict(success), definition='Cart centre alongside the off-axis box centre plane in the initial cart heading; existing task tolerances.',
        measurement='Original control-period cart/box poses, native measured finger angles, hand commands and native applied contact forces. No final-pose substitution.',
        limitation='Recorded control periods only. Geometry, natural wrists, hand visibility and video review remain separate requirements.')
    pushed = [i for i,r in enumerate(samples) if r['stage']=='push']
    if not pushed:
        return report
    baseline = samples[pushed[0]]['hand_commands']
    def opening_command(row):
        return any(np.any(np.asarray(row['hand_commands'][s])[:5] >
                             np.asarray(baseline[s])[:5]) for s in ('left','right'))
    opening = next((i for i in range(pushed[0]+1,len(samples)) if opening_command(samples[i])),None)
    if opening is None:
        return report
    tail = samples[opening:]
    stages = [r['stage'] for r in samples]
    checks['release_sequence'] = (opening>pushed[-1] and samples[opening]['stage']=='release_open'
        and 'stop' in stages[pushed[-1]+1:opening] and 'release_withdraw' in stages[opening:]
        and stages[-1]=='released')
    def clear(row):
        force = row['mean_force_n']
        return all(name in force and math.isfinite(force[name]) and force[name]==0.
                   for name in HAND_GROUPS)
    def open_fingers(row):
        return all(np.asarray(row['hand_q_rad'].get(s,[])).shape==(6,)
            and np.isfinite(row['hand_q_rad'][s]).all()
            and np.max(np.abs(np.asarray(row['hand_q_rad'][s])[1:]))<=OPEN_TOLERANCE_RAD
            and np.array_equal(np.asarray(row['hand_commands'][s])[:5],np.ones(5))
            for s in ('left','right'))
    # A transient zero-force interval is insufficient: retain the first measured
    # open sample after which all later samples stay contact-free and open.
    stable = True
    released = None
    for i in range(len(samples)-1,opening-1,-1):
        stable &= clear(samples[i]) and open_fingers(samples[i])
        if stable:
            released = i
    checks['measured_open_and_contact_free'] = released is not None
    checks['no_contact_after_release'] = released is not None and all(clear(r) for r in samples[released:])
    checks['arm_force_removed'] = all(not r['arm_force_active'] for r in tail)
    def position(i):
        row = samples[i]
        cart,box = np.asarray(row['cart_pose'][:3]),np.asarray(row['box_position'])
        delta = cart-initial[:3]
        dt = row['time_s']-samples[i-1]['time_s'] if i else 0.
        speed = (float(np.linalg.norm(cart-np.asarray(samples[i-1]['cart_pose'][:3]))/dt)
                 if dt>0. else math.inf)
        return dict(time_s=row['time_s'], stage=row['stage'],
            cart_position_world_m=cart.tolist(), box_position_world_m=box.tolist(),
            alignment_error_m=float((cart-box)@forward),
            lateral_displacement_m=float(np.linalg.norm(delta[:2]-(delta@forward)*forward[:2])),
            box_centre_distance_xy_m=float(np.linalg.norm((cart-box)[:2])),
            trolley_speed_mps=speed)
    positions = [position(i) for i in range(max(1,opening-1),len(samples))]
    checks['release_at_box'] = bool(positions) and all(
        abs(r['alignment_error_m'])<=success['distance_tolerance_m']
        and r['lateral_displacement_m']<=success['lateral_tolerance_m']
        and r['trolley_speed_mps']<=success['stopped_speed_mps'] for r in positions)
    report.update(passed=all(checks.values()), opening=position(opening-1),
        first_open_command_period_end=position(opening),
        released=None if released is None else position(released),
        final=position(len(samples)-1), checked_release_samples=len(positions),
        max_release_alignment_error_m=max(abs(r['alignment_error_m']) for r in positions),
        max_release_speed_mps=max(r['trolley_speed_mps'] for r in positions))
    return report


def recorded_release_check(controls, initial_cart_pose, cart_body, box_body, success):
    """Adapt the original 50 Hz trace without trusting its result/event flags."""
    samples = []
    for row in controls:
        if not {'body_q','inspire_cmd','hand_q_rad','arm_contact_force_reference'}<=row.keys():
            return dict(passed=False, error='Complete native release measurements are missing')
        forces = row['arm_contact_force_reference'] or {}
        samples.append(release_sample(time_s=row['sim_time_s'],stage=row['stage'],
            cart_pose=row['body_q'][cart_body],box_position=row['body_q'][box_body][:3],
            hand_commands=row['inspire_cmd'],hand_q_rad=row['hand_q_rad'],
            mean_force_n=(row.get('contact_impulses') or {}).get('mean_force_n',{}),
            arm_force_active=any(np.any(v['force_reference_world_n']) for v in forces.values())))
    return check_release(samples,initial_cart_pose,success)
