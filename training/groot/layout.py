"""How the benchmark state and action vectors map to GR00T's named groups."""
STATE = {
    'g1': {'left_leg': (0, 6), 'right_leg': (6, 12), 'waist': (12, 15), 'left_arm': (15, 22), 'right_arm': (22, 29),
           'left_hand': (29, 35), 'right_hand': (35, 41), 'projected_gravity': (41, 44)},
    'h2_sharpa': {'left_leg': (0, 6), 'right_leg': (6, 12), 'waist': (12, 15), 'left_arm': (15, 22),
                  'right_arm': (22, 29), 'head': (29, 31), 'left_hand': (31, 53), 'right_hand': (53, 75),
                  'projected_gravity': (75, 78)},
}
ACTION = {
    76: {'motion_token': (0, 64), 'left_hand_joints': (64, 70), 'right_hand_joints': (70, 76)},
    75: {'body_target': (0, 31), 'left_hand_target': (31, 53), 'right_hand_target': (53, 75)},
    82: {'body_target': (0, 31), 'left_hand_target': (31, 53), 'right_hand_target': (53, 75), 'planner': (75, 82)},
}
CAMERAS = {'g1': ('ego_view', 'chest'), 'h2_sharpa': ('head', 'chest')}
# the body-joint groups the augmentation perturbs
BODY = ('left_leg', 'right_leg', 'waist', 'left_arm', 'right_arm', 'head')
HORIZON = 16
MODALITY_CONFIG = {76: 'modality_g1.py', 75: 'modality_h2.py', 82: 'modality_h2_planner.py'}
