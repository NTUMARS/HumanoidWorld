"""Apply A7 planned initial conditions to a recorded execution definition.

Initial conditions and authored physical door variants share the same scene definition.
"""
from __future__ import annotations
from copy import deepcopy
import math

from ..room_layouts import install_room, is_rebuilt


def prepare_execution(execution, case):
    result = deepcopy(execution)
    scene = result['actual_initial_scene']
    randomization = result['collection_randomization']
    nominal = randomization['nominal_world_pose']
    if len(nominal) != 6:
        raise ValueError('A7 needs a six-element nominal robot pose')
    pose = scene['robot_initial_pose']
    objects = scene['fixed_objects']
    matches = [o for o in objects if o.get('name') == 'lower_cabinets_left_3']
    if len(matches) != 1:
        raise ValueError('expected one A7 target cabinet')
    cabinet = matches[0]
    expected = 'assets/articulated/project/lower_cabinets_left_3/b10_right_hinge_100deg.usda'
    if cabinet.get('adapter_usd') != expected:
        raise ValueError('A7 reference cabinet does not use the recorded 100-degree baseline asset')
    variant = case['variant']
    kind = variant['kind']
    if kind == 'initial_door_angle_offset' and case['target_door_initial_deg'] > 100.:
        from .door_geometry import resolve_variant
        cabinet['adapter_usd'] = resolve_variant('hinge_120')
    if kind == 'door_dimensions':
        from .door_geometry import resolve_variant
        if variant.get('right_width_scale') == 1.1 and variant.get('left_width_scale') == .9 and 'right_height_scale' not in variant:
            asset_kind = 'width'
        elif variant.get('right_height_scale') == .9 and 'right_width_scale' not in variant:
            asset_kind = 'height'
        else:
            raise ValueError('unsupported physical door dimensions')
        cabinet['adapter_usd'] = resolve_variant(asset_kind)
    base_position = list(nominal[:3])
    base_rotation = list(nominal[3:])
    offset = dict(case['robot_offset'])
    if is_rebuilt(case):
        install_room('A7', scene, case, cabinet)
    pose['position'] = [base_position[0]+offset['x_m'], base_position[1]+offset['y_m'], base_position[2]]
    pose['rotation_deg'] = [base_rotation[0], base_rotation[1], base_rotation[2]+offset['yaw_deg']]
    cabinet.setdefault('initial_joint_deg', {})['right_hinge'] = case['target_door_initial_deg']
    if kind == 'cabinet_translation':
        cabinet['position_m'][1] += variant['y_m']
    if kind == 'adjacent_left_right_door_open':
        adjacent = [o for o in objects if o.get('name') == 'lower_cabinets_left_2']
        if len(adjacent) != 1:
            raise ValueError('expected one A7 adjacent left cabinet')
        adjacent[0].setdefault('initial_joint_deg', {})['right_hinge'] = variant['initial_angle_deg']
    sampled = case['robot_offset']
    randomization.update(seed=case['scene_seed'], offset_x_m=sampled['x_m'], offset_y_m=sampled['y_m'],
                         offset_yaw_deg=sampled['yaw_deg'], initial_right_cabinet_deg=case['target_door_initial_deg'])
    if 'nominal_right_cabinet_deg' in randomization:
        randomization['offset_right_cabinet_deg'] = (
            case['target_door_initial_deg'] - randomization['nominal_right_cabinet_deg'])
    result['evaluation_case'] = deepcopy(case)
    return result


def visual_settings(case):
    kind = case['variant']['kind']
    return {'A7_APPEARANCE_PRESET':kind if kind in ('lighting','color','overexposure') else 'normal',
            'A7_DOOR_APPEARANCE':kind if kind in ('wood','gray') else 'normal',
            'A7_RGB_CONDITION':kind if kind in ('noise_3','blur_3') else 'normal',
            'A7_HEAD_PITCH_DELTA_DEG':'5' if kind == 'head_pitch_plus5' else '0'}


def prepare_neutral(execution, neutral, case):
    """Align the startup check and stand command with the generated scene."""
    execution = deepcopy(execution)
    neutral = deepcopy(neutral)
    pose = execution['actual_initial_scene']['robot_initial_pose']
    roll, pitch, yaw = (math.radians(v) / 2 for v in pose['rotation_deg'])
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    quat = [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy]
    neutral['observation_before']['floating_base_pose'] = list(pose['position']) + quat
    variant = case['variant']
    if variant['kind'] == 'initial_arm_offset':
        audit = execution.setdefault('neutral_start_audit', {})
        reference = list(neutral['reference']['full_body_row'])
        if len(reference) != 29 or not all(math.isfinite(float(v)) for v in reference):
            raise ValueError('expected a finite 29-joint neutral reference')
        upper = list(audit.get('fixed_upper_body_position', reference))
        if len(upper) not in (17, 29) or not all(math.isfinite(float(v)) for v in upper):
            raise ValueError('expected a finite 17- or 29-joint stand reference')
        shoulder = math.radians(variant['right_shoulder_pitch_deg'])
        elbow = math.radians(variant['right_elbow_deg'])
        # 17-item planner packets interleave left/right after three waist joints.
        shoulder_index, elbow_index = (4, 10) if len(upper) == 17 else (22, 25)
        upper[shoulder_index] += shoulder
        upper[elbow_index] += elbow
        reference[22] += shoulder
        reference[25] += elbow
        audit['fixed_upper_body_position'] = upper
        neutral['reference']['full_body_row'] = reference
    return execution, neutral


def verify_hinge_start(angle_deg, limited, lower_rad, upper_rad):
    """Reject an initial angle that a compiled hinge would immediately constrain."""
    values = [float(angle_deg), float(lower_rad), float(upper_rad)]
    if not all(math.isfinite(value) for value in values):
        raise ValueError('non-finite A7 hinge configuration')
    lower, upper = math.degrees(values[1]), math.degrees(values[2])
    if limited and (values[0] < lower - 1e-4 or values[0] > upper + 1e-4):
        raise ValueError(f'A7 initial angle {values[0]:.3f} degrees is outside compiled hinge limits [{lower:.3f}, {upper:.3f}]; use the approved matching hinge asset')
