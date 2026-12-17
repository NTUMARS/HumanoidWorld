"""Compile a fixed parcel case using the A12 task configuration."""

from __future__ import annotations

from copy import deepcopy
import math
import json
from pathlib import Path

IMAGE = {
    'color_cast': {'rgb_gain': [0.72, 0.92, 1.28]},
    'overexposure': {'exposure_ev': 2.0},
    'noise_blur': {'blur_sigma_px': 2.5, 'noise_sigma': 18.0},
}
DISPLAY = {
    'camera_pitch': {'camera_pitch_deg': {'head': -12.0, 'chest': -12.0}},
}
CARTON_SCALE = {'smaller_carton': 0.90, 'larger_carton': 1.10}


def compile_case(case, clean_config):
    config = deepcopy(clean_config)
    profile = json.loads(Path(__file__).with_name('profiles.json').read_text())
    levels = ['L3']
    layout_seed = case.layout_seed
    variant = case.variant
    display, image = {}, {}
    if case.category == 'A':
        image = IMAGE.get(variant, {})
        display = profile['display'].get(variant, DISPLAY.get(variant, {}))
    elif case.category == 'C':
        asset = (profile or {}).get('carton_assets', {}).get(variant)
        if not asset:
            raise ValueError(
                f'A12/{variant}: missing registered {CARTON_SCALE[variant]}× carton and collision asset'
            )
        instance = next(item for item in config['layout']['add_instances'] if item['name'] == 'parcel')
        instance['asset_id'] = asset['asset_id']
        instance['adapter_usd'] = asset['adapter_usd']
    elif case.category == 'D':
        side = variant.split('_')[0]
        joint = f'{side}_shoulder_roll_joint'
        expert = config['expert']
        names = (
            'shoulder_pitch',
            'shoulder_roll',
            'shoulder_yaw',
            'elbow',
            'wrist_roll',
            'wrist_pitch',
            'wrist_yaw',
        )
        delta = profile['arm_deltas_rad'][side]
        for name in ('carry_seed_posture', 'standing_arm_drive', 'carry_posture'):
            angles = expert[name]
            if name != 'carry_posture':
                angles[joint] += 0.04 if side == 'left' else -0.04
            for dof, value in zip(names, delta, strict=True):
                angles[f'{side}_{dof}_joint'] += value
    elif case.category == 'E':
        alternate = (profile or {}).get('transfer_configs', {}).get(variant)
        if not alternate:
            raise ValueError(f'A12/{variant}: missing calibrated scene-transfer configuration')
        if alternate['scene'] != variant or alternate['id'] != config['id']:
            raise ValueError(f'A12/{variant}: mismatched scene or task in transfer configuration')
        config = deepcopy(alternate)
        from humanoid_newton.env.seed import resolve_episode

        # Sample in Scan081 because the layout RNG also keys on scene ID.
        offset = resolve_episode(clean_config, layout_seed, ('L3',))['values']['L3']
        start = config['layout']['robot_start']
        dx, dy = offset['dx_m'], offset['dy_m']
        angle = math.radians(config['success']['room_yaw_deg'] - clean_config['success']['room_yaw_deg'])
        x, y = start['position_xy_m']
        start['position_xy_m'] = [
            x + dx * math.cos(angle) - dy * math.sin(angle),
            y + dx * math.sin(angle) + dy * math.cos(angle),
        ]
        start['yaw_deg'] += offset['dyaw_deg']
        # A measured pre-action collision may require clearance along the room x-axis.
        shift = profile.get('start_clearance_m', {}).get(case.case_id, 0.0)
        if shift:
            if not math.isfinite(shift) or abs(shift) > 0.15:
                raise ValueError('Unexpected doorway start clearance')
            axis = math.radians(config['success']['room_yaw_deg'])
            x, y = start['position_xy_m']
            start['position_xy_m'] = [x + shift * math.cos(axis), y + shift * math.sin(axis)]
        levels.remove('L3')
    return config, levels, layout_seed, display, image
