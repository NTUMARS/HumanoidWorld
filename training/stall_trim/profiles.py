"""Signal profiles: which dataset columns make up the command and measured-motion factors, and their limits.

A profile maps every group to a list of alternatives; an alternative is a list of parts ('<parquet column>', index
list or None) in data/ or ('sim:<column>', ...) in the sim sidecar, concatenated; the first alternative whose columns all
exist is used, a group with none is left out.
Limits are max - min over a stall, in the column's unit. Images: every video feature of info.json (the training views;
extras/ are review cameras and are not read). `success`: the task-success flag whose flip frame is protected.

g1_sonic_inspire: calibrated with simulator truth on all 150 episodes of B6 (86 % of truly still frames found, inside
stalls the robot really moves 0.55 % of the time and objects 0.9 %) and checked with calibrate.py on 25 episodes each of
B7 and C6 (recall 0.84 to 0.90, robot motion in stalls 0.07 to 0.53 %). A new robot or action contract needs its own
profile and the same calibration (README.md).
"""

G1_SONIC_INSPIRE = dict(
    name='g1_sonic_inspire',
    detect=('action.motion_token', 'observation.inspire_left_hand_state'),
    motion={
        'body': [[('observation.state', list(range(29)))]],              # 29 measured body joints, rad
        'hands': [[('observation.inspire_left_hand_state', None),      # 12 measured INSPIRE DOFs, [0, 1]
                   ('observation.inspire_right_hand_state', None)]],
        'gravity': [[('observation.projected_gravity', None)]],
        'wrists': [[('observation.eef_state', [0, 1, 2, 7, 8, 9])]],    # both wrist positions, m
        'base': [[('sim:sim.base_pose_world', [0, 1, 2])], [('observation.root_position', None)]],  # pelvis, m
    },
    command={
        'hand_cmd': [[('teleop.inspire_left_hand_cmd', None), ('teleop.inspire_right_hand_cmd', None)]],
        'planner': [[('teleop.planner_movement', None), ('teleop.planner_facing', None), ('teleop.planner_speed', None)]],
    },
    token='action.motion_token',
    success='sim:sim.success',
    limits=dict(
        vis=6.0, rot_deg=1.5, scale=0.02, shift=4.0,
        tok_quant=1 / 16, tok_q=1, tok_n=3,
        hand_cmd=0.01, planner=1e-3,
        body=0.02, hands=0.01, gravity=0.01, wrists=0.003, base=0.003,
    ),
)

# H2 + Sharpa datasets. Check every column against the dataset's meta/info.json and run calibrate.py (see README.md)
# before using it. The joint targets are piecewise constant while the robot moves, so they must never be the only
# command signal. The measured joints carry the motion.
H2_SHARPA = dict(
    name='h2_sharpa',
    detect=('action.arms', 'action.body_target'),
    motion={
        'body': [[('observation.state', list(range(31)))]],             # 31 body joints incl. head, rad
        'hands': [[('observation.state', list(range(31, 75)))]],        # 22 + 22 Sharpa joints, rad
        'base': [[('sim:sim.base_pose_world', [0, 1, 2])]],
    },
    command={
        'arm_targets': [[('action.arms', None)]],
        'hand_targets': [[('action.hands', None)]],
        'body_targets': [[('action.body_target', None)]],
        'locomotion': [[('action.locomotion', None)]],
    },
    token=None,
    success='sim:sim.success',
    limits=dict(
        vis=6.0, rot_deg=1.5, scale=0.02, shift=4.0, tok_quant=1.0, tok_q=0, tok_n=0,
        arm_targets=0.02, hand_targets=0.02, body_targets=0.02, locomotion=1e-6,
        body=0.02, hands=0.02, base=0.003,
    ),
    calibrated=False,
)

PROFILES = {p['name']: p for p in (G1_SONIC_INSPIRE, H2_SHARPA)}


def pick(info, name=None):
    if name:
        return PROFILES[name]
    feats = info['features']
    hits = [p for p in PROFILES.values() if all(c in feats for c in p['detect'])]
    assert len(hits) == 1, f'no unique profile for this dataset ({[p["name"] for p in hits]}); pass --profile or add one'
    return hits[0]
