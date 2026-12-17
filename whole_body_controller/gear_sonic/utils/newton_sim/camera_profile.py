"""Explicit RGB pinhole intrinsics; never label nominal specs as calibration."""
import json
import math
from pathlib import Path


DEFAULT_PROFILE = Path(__file__).resolve().parents[3] / 'configs/cameras/d455_rgb_nominal.json'


def load_profile(path=None, width=None, height=None):
    profile = json.loads(Path(path or DEFAULT_PROFILE).read_text())
    for key in ('width', 'height', 'fx', 'fy', 'cx', 'cy'):
        if not isinstance(profile.get(key), (int, float)) or not math.isfinite(profile[key]):
            raise ValueError(f'Invalid camera parameter: {key}')
    if any(profile[k] <= 0 for k in ('width', 'height', 'fx', 'fy')):
        raise ValueError('Camera dimensions and focal lengths must be positive')
    w = int(width if width is not None else profile.get('output_width', profile['width']))
    h = int(height if height is not None else profile.get('output_height', profile['height']))
    if w <= 0 or h <= 0:
        raise ValueError('Output dimensions must be positive')
    sx, sy = w / profile['width'], h / profile['height']
    result = dict(profile)
    result['source_resolution'] = [profile['width'], profile['height']]
    result.update(width=w, height=h, fx=profile['fx']*sx, fy=profile['fy']*sy,
                  cx=profile['cx']*sx, cy=profile['cy']*sy)
    result['K'] = [[result['fx'], 0, result['cx']],
                   [0, result['fy'], result['cy']], [0, 0, 1]]
    result['horizontal_fov_deg'] = math.degrees(
        math.atan(result['cx']/result['fx']) + math.atan((w-result['cx'])/result['fx']))
    result['vertical_fov_deg'] = math.degrees(
        math.atan(result['cy']/result['fy']) + math.atan((h-result['cy'])/result['fy']))
    return result


def apply_profile(model, camera_id, profile):
    """Convert top-left image principal point to MuJoCo sensor-centre offsets."""
    w, h = profile['width'], profile['height']
    model.cam_resolution[camera_id] = [w, h]
    model.cam_sensorsize[camera_id] = [w, h]
    model.cam_intrinsic[camera_id] = [profile['fx'], profile['fy'],
                                    w/2-profile['cx'], h/2-profile['cy']]
    model.cam_fovy[camera_id] = profile['vertical_fov_deg']
