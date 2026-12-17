"""Shared camera authoring configuration for simulated and visual-only scenes."""
import copy
import math

from .head_camera import load_head_profile


def camera_spawns(task):
    from isaaclab.sim import PinholeCameraCfg
    from isaaclab.sim.spawners.sensors.sensors_cfg import OpenCvPinholeDistortionCfg
    cfg = task['cameras']
    if cfg.get('robot_camera_intrinsics', False):
        # Match the owning offline robot renderer's centred crop and square pixels.
        from .robot_cameras import render_intrinsics
        lens = render_intrinsics((cfg['width'], cfg['height']))['usd_lens']
        head = PinholeCameraCfg(focal_length=lens['focal_length_mm'],
            horizontal_aperture=lens['horizontal_aperture_mm'],
            vertical_aperture=lens['vertical_aperture_mm'], clipping_range=tuple(lens['clipping_range_m']))
    else:
        profile = load_head_profile(width=cfg['width'], height=cfg['height'])
        head = PinholeCameraCfg(clipping_range=(.01, 100.), distortion=OpenCvPinholeDistortionCfg(
            fx=profile['fx'], fy=profile['fy'], cx=profile['cx'], cy=profile['cy'],
            image_size=(profile['width'], profile['height']), apply_lens_distortion=False))
    spawns = {
        'third_person': PinholeCameraCfg(focal_length=24., horizontal_aperture=36., clipping_range=(.01, 100.)),
        'head_camera': head}
    if 'overview_fov_deg' in cfg:
        fov = cfg['overview_fov_deg']
        if not math.isfinite(fov) or not 10 <= fov <= 150:
            raise ValueError('Invalid overview horizontal FOV')
        spawns['third_person'] = PinholeCameraCfg(
            focal_length=18. / math.tan(math.radians(fov) / 2),
            horizontal_aperture=36., vertical_aperture=36. * cfg['height'] / cfg['width'],
            clipping_range=(.01, 100.))
    if cfg.get('left_view') == 'chest':
        spawns['third_person'] = copy.deepcopy(spawns['head_camera'])
    if cfg.get('duplicate_head_camera', False):
        if not cfg.get('enable_head_camera', True):
            raise ValueError('Duplicate head view requires the head camera')
        spawns['head_camera_b'] = copy.deepcopy(spawns['head_camera'])
    if not cfg.get('enable_head_camera', True):
        del spawns['head_camera']
    return spawns
