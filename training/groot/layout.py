"""How the benchmark state and action vectors map to GR00T's named groups."""
STATE = {
    'g1': {'left_leg': (0, 6), 'right_leg': (6, 12), 'waist': (12, 15), 'left_arm': (15, 22), 'right_arm': (22, 29),
           'left_hand': (29, 35), 'right_hand': (35, 41), 'projected_gravity': (41, 44)},
}
ACTION = {
    76: {'motion_token': (0, 64), 'left_hand_joints': (64, 70), 'right_hand_joints': (70, 76)},
}
CAMERAS = {'g1': ('ego_view', 'chest')}
# the body-joint groups the augmentation perturbs
BODY = ('left_leg', 'right_leg', 'waist', 'left_arm', 'right_arm')
HORIZON = 16
MODALITY_CONFIG = {76: 'modality_g1.py'}
