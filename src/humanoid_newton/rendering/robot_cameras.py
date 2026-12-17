"""Head and chest D455 cameras of the offline episode renders: intrinsics, mount extrinsics, the USD cameras that
render them and the ``cameras.json`` record that the LeRobot export copies into ``meta/sim_episodes.jsonl``.

Views are the video keys of the real G1 + INSPIRE datasets, on the registered D455 mounts (``camera_mounts`` in
``assets/robots/g1/asset.json``, team CAD):

    ego_view  head mount, optical axis 56 deg below the torso's x axis (CAD 50 + 6)
    chest     chest mount, mounted upside down; the image is turned 180 deg about the optical axis, so it is
              stored upright, as the real dataset stores it

Intrinsics: neither camera is calibrated. The project's only D455 colour numbers are the nominal profile
``whole_body_controller/configs/cameras/d455_rgb_nominal.json`` (1280 x 800 undistorted pinhole, fx 640,
fy 627.87, centre (640, 400), from the spec field of view 90 x 65 deg; the physics profile's head camera uses it
scaled to 640 x 400). The real videos are 640 x 480 RealSense colour. A 4:3 colour mode of the 16:10 sensor is a
centred crop scaled to the output size, so the profile scales consistently (one factor for both axes, 0.6 here) to
fx 384, fy 376.72, centre (320, 240). The renders use square pixels (aperture aspect = image aspect) with the
scaled fy, i.e. the profile's 65 deg vertical field of view (fx = fy = 376.72 px, 80.7 deg horizontal), as the 56 deg
head pitch fit assumed. The 1.9 % between fx 384 and 376.72 comes from the spec's rounded 90 x 65 deg; a device calibration
replaces all of this (put it in the profile).
"""
import json
import math
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
NOMINAL_PROFILE = REPO_ROOT / 'whole_body_controller/configs/cameras/d455_rgb_nominal.json'
VIEW_MOUNTS = {'ego_view': 'head', 'chest': 'chest'}  # LeRobot video key -> registered D455 mount
PARENT_BODY = 'torso_link'
HORIZONTAL_APERTURE_MM = 36.  # USD film width; the projection only depends on focal length / aperture
CLIPPING_RANGE_M = (.01, 1000.)
WORLD_FOCAL_MM = 16.  # fixed world cameras: 96.7 deg horizontal on the 36 mm aperture (debug renderers' default)
# Camera axes: USD looks along -z with +y up; OpenCV looks along +z with +y down (both +x right).
USD_TO_OPENCV = np.diag([1., -1., -1.])

NOTES = (
    'Neither camera is calibrated: nominal D455 colour intrinsics (spec field of view 90 x 65 deg, no lens '
    'distortion) on the team-CAD mounts; replace both with a device calibration when one exists '
    '(docs/unitree_g1/02_cameras.md).',
    '640 x 480 from the 1280 x 800 nominal profile: centred 4:3 crop of the 16:10 sensor scaled by one factor (0.6), '
    'as a D455 4:3 colour mode, gives fx 384, fy 376.72, centre (320, 240). Rendered with square pixels at the scaled '
    'fy (65 deg vertical, 80.7 deg horizontal field of view), as the earlier 640 x 480 renders of these mounts '
    '(evaluation/runners/eai_start_pose_views.py) and the 56 deg head pitch fit (2026-10-25); the 1.9 % to fx 384 comes '
    "from the spec's rounded field of view.",
    "The physics profile's head camera is 640 x 400 (the same profile scaled by 0.5); these offline renders are "
    '640 x 480 like the real RealSense colour videos.',
    'Head camera 56 deg down (CAD 50 + 6). The chest D455 is mounted upside down; its image is '
    'turned 180 deg about the optical axis and stored upright, as the real dataset stores it.',
    'Undistorted pinhole: lens distortion, motion blur, rolling shutter and sensor noise are not simulated; exposure '
    'and white balance only as the per-view RGB gain colour_gain_rgb on the rendered image (fitted to the real videos, '
    'asset.json camera_mounts.colour_gain).',
)


def load_nominal_profile(path=None) -> dict:
    """The D455 colour pinhole profile (source width/height, fx, fy, cx, cy in source pixels)."""
    path = Path(path or NOMINAL_PROFILE)
    profile = json.loads(path.read_text())
    for key in ('width', 'height', 'fx', 'fy', 'cx', 'cy'):
        value = profile.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{path}: invalid camera parameter {key}={value!r}')
    profile['path'] = str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)
    return profile


def consistent_intrinsics(profile: dict, size) -> dict:
    """The profile at output ``size`` (width, height) as the camera makes a smaller mode: one scale factor for both
    axes, so the output covers the sensor's centre, then a centred crop of what lies outside (a 4:3 mode of a 16:10
    sensor crops the sides)."""
    width, height = size
    scale = max(width/profile['width'], height/profile['height'])
    crop_x, crop_y = (scale*profile['width']-width)/2, (scale*profile['height']-height)/2
    return {'scale': scale, 'crop_px': [crop_x, crop_y], 'fx': scale*profile['fx'], 'fy': scale*profile['fy'],
            'cx': scale*profile['cx']-crop_x, 'cy': scale*profile['cy']-crop_y}


def field_of_view_deg(focal_px: float, size) -> list[float]:
    width, height = size
    return [math.degrees(2*math.atan(width/2/focal_px)), math.degrees(2*math.atan(height/2/focal_px))]


def render_intrinsics(size, profile=None) -> dict:
    """K of the rendered images at ``size``: square pixels at the consistently scaled fy, centred principal point,
    plus the USD lens that renders it and the scaled profile it comes from."""
    width, height = (int(size[0]), int(size[1]))
    profile = profile or load_nominal_profile()
    scaled = consistent_intrinsics(profile, (width, height))
    if abs(scaled['cx']-width/2) > 1e-6 or abs(scaled['cy']-height/2) > 1e-6:
        raise ValueError(f"{profile['path']}: principal point ({scaled['cx']}, {scaled['cy']}) is not the image "
                         f'centre at {width} x {height}; the render lens has no aperture offset')
    focal = scaled['fy']
    vertical_aperture = HORIZONTAL_APERTURE_MM*height/width
    return {'width': width, 'height': height, 'fx': focal, 'fy': focal, 'cx': width/2, 'cy': height/2,
            'K': [[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]],
            'fov_deg': field_of_view_deg(focal, (width, height)),
            'usd_lens': {'focal_length_mm': focal*HORIZONTAL_APERTURE_MM/width,
                         'horizontal_aperture_mm': HORIZONTAL_APERTURE_MM, 'vertical_aperture_mm': vertical_aperture,
                         'clipping_range_m': list(CLIPPING_RANGE_M)},
            'profile': {key: profile[key] for key in ('path', 'width', 'height', 'fx', 'fy', 'cx', 'cy')},
            'profile_scaled': scaled}


def mount_pose(view: str):
    """(position m, scipy Rotation) of the view's USD camera in the torso_link frame: the colour imager of the
    registered D455 mount, image rotation included (camera_mounts.optical_pose)."""
    from .camera_mounts import optical_pose
    return optical_pose(VIEW_MOUNTS[view])


def points_in_image(points_world, parent_position, parent_rotation, view: str, size=(640, 480)):
    """Pixel coordinates (n, 2) of world points in the view's mounted camera and whether each lies inside the image:
    the camera's registered mount on the parent body (torso_link) at ``parent_position`` / ``parent_rotation``
    (3 x 3, world from parent) and the render intrinsics at ``size``. Points behind the camera count as outside.
    Hand-visibility rule: while a hand reaches for or releases an object, the head or the
    chest camera must see the whole hand; experts check their planned poses with this before committing to them."""
    position, rotation = mount_pose(view)
    camera_position = np.asarray(parent_position, float) + np.asarray(parent_rotation, float) @ np.asarray(position, float)
    camera_rotation = np.asarray(parent_rotation, float) @ rotation.as_matrix() @ USD_TO_OPENCV
    K = np.asarray(render_intrinsics(size)['K'], float)
    local = (np.asarray(points_world, float).reshape(-1, 3) - camera_position) @ camera_rotation
    depth = local[:, 2]
    uv = (local[:, :2]/np.maximum(depth[:, None], 1e-6))*np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    inside = (depth > .02) & (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    return uv, inside


def opencv_extrinsics(position, rotation) -> dict:
    """Camera-to-parent transform of a USD camera pose in OpenCV optical axes (x right, y down, z forward), and the
    optical axis' yaw, downward pitch and roll in the parent frame (roll 0: image up towards the parent's +z)."""
    from scipy.spatial.transform import Rotation
    matrix = rotation.as_matrix() @ USD_TO_OPENCV
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = matrix, np.asarray(position, float)
    right, down, forward = matrix.T
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    angle = lambda radians: round(math.degrees(radians), 9) + 0.  # noqa: E731 - no -0.0 in the JSON
    clean = lambda values: (np.round(np.asarray(values, float), 12) + 0.).tolist()  # noqa: E731 - no 1e-16 residues
    return {'T_parent_camera': clean(transform), 'translation_m': clean(transform[:3, 3]),
            'quaternion_wxyz': clean([w, x, y, z]),
            'yaw_deg': angle(math.atan2(forward[1], forward[0])),
            'pitch_down_deg': angle(math.asin(float(np.clip(-forward[2], -1., 1.)))),
            'roll_deg': angle(math.atan2(right[2], -down[2]))}


AUTO_EXPOSURE_FILE = REPO_ROOT/'assets/robots/g1/camera_look/auto_exposure.json'


class AutoExposureLook:
    """A D455 colour imager's auto exposure and response on a rendered robot view (stateful over one video): each
    frame is scaled in linear light by the gain that brings its mean luminance (8-bit, Rec. 601 weights, on a
    subsampled copy) to ``target_y``, that gain smoothed over time (exponential, time constant ``tau_s``; the
    first frame unsmoothed) and clamped to ``gain_limits``, then mapped by the per-channel quantile ``knots`` fitted
    on such exposed renders against the real videos. The real head and chest videos of two tasks hold their
    per-frame mean luminance at about 100-110 whatever the scene; the renders' fixed exposure left a bed scene 30
    brighter with 10-22 % of the head view clipped."""

    def __init__(self, target_y, tau_s, frame_dt_s, knots, gain_limits=(.25, 4.), matrix=None, chroma=None, luma=None):
        self.target_y, self.knots = float(target_y), knots
        # optional luminance curve after the knots, {x: [...], y: [...]} on BT.601 luminance: each pixel's RGB scaled by
        # y_new / y, so its chroma stays in proportion (per-channel knots steep enough to give the head
        # view's cushion its real spread multiplied the scan's faint stains into orange bands)
        self.luma = None if not luma else (np.asarray(luma['x'], np.float32), np.asarray(luma['y'], np.float32))
        # optional chroma rotation and scale after the knots (BT.601 YCbCr), interpolated in luma between two knots:
        # {y_knots: [y0, y1], scale: [s0, s1], rotate_deg: [t0, t1]} (e.g. the scan's lavender bedspread lights and
        # navy darks against the real imager's neutral lights and teal darks)
        self.chroma = chroma
        # optional 3 x 4 colour matrix (linear light, after the exposure, before the knots): the scene's hue and
        # saturation as the real imager records them (a per-channel curve cannot turn navy into teal)
        self.matrix = None if matrix is None else np.asarray(matrix, np.float32)
        self.alpha = 1. - math.exp(-float(frame_dt_s)/max(float(tau_s), 1e-6))
        self.limits = (math.log(gain_limits[0]), math.log(gain_limits[1]))
        self.log_gain = None
        self.gains = []

    @staticmethod
    def _exposed(linear, gain):
        return np.clip(linear*gain, 0., 1.)**(1/2.2)*255.

    def gain_for(self, image) -> float:
        """The gain that exposes ``image`` (float RGB 0..255) to the target mean luminance (bisection in log gain)."""
        small = (np.asarray(image, np.float32)[::6, ::6]/255.)**2.2
        lo, hi = self.limits
        for _ in range(18):
            mid = .5*(lo + hi)
            y = float((self._exposed(small, math.exp(mid)) @ np.array([.299, .587, .114], np.float32)).mean())
            lo, hi = (mid, hi) if y < self.target_y else (lo, mid)
        return .5*(lo + hi)

    def expose(self, image):
        """The exposed image before the response mapping (float RGB 0..255); advances the exposure state."""
        wanted = self.gain_for(image)
        self.log_gain = wanted if self.log_gain is None else self.log_gain + self.alpha*(wanted - self.log_gain)
        self.gains.append(math.exp(self.log_gain))
        return self._exposed((np.asarray(image, np.float32)/255.)**2.2, math.exp(self.log_gain)).astype(np.float32)

    def colour(self, exposed):
        """The colour matrix on an exposed image (float RGB 0..255); the identity without one."""
        if self.matrix is None:
            return exposed
        linear = (np.asarray(exposed, np.float32)/255.)**2.2
        linear = linear @ self.matrix[:, :3].T + self.matrix[:, 3]
        return (np.clip(linear, 0., 1.)**(1/2.2)*255.).astype(np.float32)

    def chroma_map(self, image):
        """The luma-dependent chroma rotation and scale on a float RGB image (0..255); the identity without one."""
        if not self.chroma:
            return image
        image = np.asarray(image, np.float32)
        y = image @ np.array([.299, .587, .114], np.float32)
        cb, cr = (image[..., 2] - y)*.564, (image[..., 0] - y)*.713
        (y0, y1), (s0, s1), (t0, t1) = self.chroma['y_knots'], self.chroma['scale'], self.chroma['rotate_deg']
        w = np.clip((y - y0)/(y1 - y0), 0., 1.)
        scale, angle = (1. - w)*s0 + w*s1, np.radians((1. - w)*t0 + w*t1)
        c, s = scale*np.cos(angle), scale*np.sin(angle)
        new_cb, new_cr = c*cb - s*cr, s*cb + c*cr  # (cb + i cr) times scale e^(i angle)
        if self.chroma.get('blue_only'):
            # only the bluish colours (the scan's bedspread) move: weight cos(angle to +Cb), zero for warm colours (the
            # wood of a desk turned pink under the full rotation)
            b = np.clip(cb/(np.hypot(cb, cr) + 1e-6), 0., 1.)
            # the other colours only desaturate by warm_scale (e.g. the desk's wood reads chroma 17 in the real chest
            # view against 44 rendered; 1 keeps them)
            k = float(self.chroma.get('warm_scale', 1.))
            if self.chroma.get('hue_scale'):
                # hue_scale {angles_deg, scales}: the other colours' chroma scale by their hue (atan2(Cr, Cb); 90 red,
                # 180 yellow, 270 green), circular linear between the table's angles, in place of warm_scale (one
                # scale either left the scan's pink casts on the walls or took the cushion's cream)
                table = self.chroma['hue_scale']
                angles = np.asarray(table['angles_deg'], np.float32)
                scales = np.asarray(table['scales'], np.float32)
                hue = np.degrees(np.arctan2(cr, cb)) % 360.
                k = np.interp(hue, np.r_[angles - 360., angles, angles + 360.], np.r_[scales, scales, scales])
            new_cb = cb + b*(new_cb - cb) + (1. - b)*(k - 1.)*cb
            new_cr = cr + b*(new_cr - cr) + (1. - b)*(k - 1.)*cr
        cb, cr = new_cb, new_cr
        tables = self.chroma.get('hue_luma') or []
        # hue_luma: one table or a list of tables, each with its own chroma gate, applied in turn (e.g.
        # the desk's wood, chroma 17, lifted at the cushion's hue without the cushion, chroma 10)
        for table in ([tables] if isinstance(tables, dict) else tables):
            # hue_luma {angles_deg, scales, chroma}: luminance scaled by the hue (circular linear, as hue_scale), in full
            # for pixels with at least ``chroma`` of chroma and less for greyer ones, so neutral greys and whites keep
            # theirs (e.g. the scan's carpet sits brighter against the bedspread's navy squares than in the
            # real view, an order no monotone curve can swap)
            angles = np.asarray(table['angles_deg'], np.float32)
            gains = np.asarray(table['scales'], np.float32)
            hue = np.degrees(np.arctan2(cr, cb)) % 360.
            g = np.interp(hue, np.r_[angles - 360., angles, angles + 360.], np.r_[gains, gains, gains])
            # chroma_from (default 0): the weight rises from that chroma to ``chroma`` (e.g. the
            # bedspread's navy squares, chroma 15, sit as dark as the carpet, chroma 6, in the scan's baked light, where
            # the real camera shows them 1.3 times brighter; their grey bands share the navy's hue at chroma 6)
            c_from = float(table.get('chroma_from', 0.))
            w = np.clip((np.hypot(cb, cr) - c_from)/max(float(table.get('chroma', 8.)) - c_from, 1e-6), 0., 1.)
            y = y*(1. + w*(g - 1.))
        r, b = y + cr/.713, y + cb/.564
        g = (y - .299*r - .114*b)/.587
        return np.clip(np.stack([r, g, b], -1), 0., 255.).astype(np.float32)

    def luma_map(self, image):
        """The luminance curve on a float RGB image (0..255), chroma in proportion; a pixel whose largest channel would
        pass 255 moves towards its new luminance instead (hue kept, no single channel clipped); the identity without
        one."""
        if self.luma is None:
            return image
        image = np.asarray(image, np.float32)
        y = image @ np.array([.299, .587, .114], np.float32)
        y_new = np.interp(y, *self.luma).astype(np.float32)
        out = image*(y_new/np.maximum(y, 1e-3))[..., None]
        top = out.max(-1)
        t = np.clip((255. - y_new)/np.maximum(top - y_new, 1e-3), 0., 1.)[..., None]
        out = np.where((top > 255.)[..., None], y_new[..., None] + t*(out - y_new[..., None]), out)
        return np.clip(out, 0., 255.).astype(np.float32)

    def respond(self, exposed):
        """The response on an exposed image: the knots, the luminance curve, the chroma map."""
        if self.knots is not None:
            exposed = np.stack([np.interp(exposed[..., c], *self.knots[c]) for c in range(3)], -1).astype(np.float32)
        return self.chroma_map(self.luma_map(exposed))

    def __call__(self, image):
        return self.respond(self.colour(self.expose(image)))


def task_camera_look(task_id):
    """A task's robot-view look (configs/tasks/<id>.yaml ``camera_look``): 'auto_exposure' or None (the mounts')."""
    if not task_id:
        return None
    import yaml
    path = REPO_ROOT/'configs/tasks'/f'{task_id}.yaml'
    return (yaml.safe_load(path.read_text()) or {}).get('camera_look') if path.is_file() else None


def view_colour_look(view: str, task_id=None, frame_dt_s=1/30):
    """The robot view's sim -> real colour mapping as a function of a float RGB image (0..255): the mount's
    ``colour_lut`` (an .npz of per-channel quantile knots, ``R_sim``/``R_real`` ..., fitted on real D455 videos
    against raw renders) or else the per-channel ``colour_gain_rgb``; the
    identity with ``HB_VIEW_LOOK=raw`` (the renders a LUT is fitted on). Returns (function, record)."""
    import os
    from .camera_mounts import camera_mounts
    mount = camera_mounts()['mounts'][VIEW_MOUNTS[view]]
    if os.environ.get('HB_VIEW_LOOK') == 'raw':
        return (lambda image: image), {'look': 'raw'}
    if os.environ.get('HB_VIEW_LOOK') == 'auto_exposure' or task_camera_look(task_id) == 'auto_exposure':
        # the task's opt-in (configs/tasks/<id>.yaml camera_look) or HB_VIEW_LOOK=auto_exposure:
        # assets/robots/g1/camera_look/auto_exposure.json (target, time constant, gain limits, the response's LUT)
        looks = json.loads(AUTO_EXPOSURE_FILE.read_text())
        params = looks['views'][view]
        task_fit = task_id in looks.get('tasks', {})
        if task_fit:  # a task's own fit (its real demos): target, knots, chroma
            params = dict(params, **looks['tasks'][task_id]['views'][view])
        knots = None
        if os.environ.get('HB_VIEW_LOOK_AE_ONLY') != '1' and (params.get('knots') or params.get('lut')):
            # the knots in the JSON (tracked); the .npz copy only if they are absent (assets' .npz are git-ignored)
            data = params.get('knots') or np.load(REPO_ROOT/params['lut'])
            knots = [(np.asarray(data[f'{c}_sim'], float), np.asarray(data[f'{c}_real'], float)) for c in 'RGB']
        full = os.environ.get('HB_VIEW_LOOK_AE_ONLY') != '1'
        matrix, chroma = (params.get('colour_matrix'), params.get('chroma')) if full else (None, None)
        luma = params.get('luma_curve') if full else None
        look = AutoExposureLook(params['target_y'], params['tau_s'], frame_dt_s, knots, params.get('gain_limits', (.25, 4.)),
                                matrix, chroma, luma)
        return look, {'look': 'auto_exposure', 'params': str(AUTO_EXPOSURE_FILE.relative_to(REPO_ROOT)),
                      'task_fit': task_fit, 'target_y': params['target_y'],
                      'tau_s': params['tau_s'], 'lut': params.get('lut'), 'colour_matrix': matrix, 'chroma': chroma,
                      'luma_curve': luma is not None}
    if mount.get('colour_lut'):
        path = REPO_ROOT / mount['colour_lut']
        data = np.load(path)
        knots = [(np.asarray(data[f'{c}_sim'], float), np.asarray(data[f'{c}_real'], float)) for c in 'RGB']

        def look(image):
            image = np.asarray(image, np.float32)
            return np.stack([np.interp(image[..., c], *knots[c]) for c in range(3)], -1).astype(np.float32)
        return look, {'look': 'lut', 'colour_lut': mount['colour_lut']}
    gain = np.asarray(mount.get('colour_gain_rgb', (1., 1., 1.)), float)
    return (lambda image: image*gain), {'look': 'gain', 'colour_gain_rgb': gain.tolist()}


def view_colour_gain(view: str) -> np.ndarray:
    """Per-channel RGB gain of a robot view's rendered image (the mount's ``colour_gain_rgb``; ones when absent):
    the exposure and white-balance stand-in fitted to the real D455 videos (asset.json camera_mounts.colour_gain)."""
    from .camera_mounts import camera_mounts
    return np.asarray(camera_mounts()['mounts'][VIEW_MOUNTS[view]].get('colour_gain_rgb', (1., 1., 1.)), float)


def mount_record(view: str, size, *, parent_label=None, profile=None) -> dict:
    """cameras.json entry of one robot view."""
    from .camera_mounts import camera_mounts
    intrinsics = render_intrinsics(size, profile)
    mount = VIEW_MOUNTS[view]
    position, rotation = mount_pose(view)
    extrinsics = opencv_extrinsics(position, rotation)
    angles = {key: extrinsics.pop(key) for key in ('yaw_deg', 'pitch_down_deg', 'roll_deg')}
    return {'mount': mount, 'device': 'Intel RealSense D455 colour imager (Isaac rsd455.usd display)',
            'calibrated': False, 'resolution': [intrinsics['width'], intrinsics['height']],
            'K': intrinsics['K'], 'distortion': {'model': 'none', 'coefficients': []},
            'fov_deg': intrinsics['fov_deg'], 'parent_body': PARENT_BODY, 'parent_body_label': parent_label,
            'extrinsics': {'convention': 'T_parent_camera maps camera coordinates (OpenCV optical axes: x right, '
                                         'y down, z forward) to the parent body frame (x forward, y left, z up), '
                                         'metres',
                           **extrinsics},
            **angles, 'image_rotation_deg': camera_mounts()['mounts'][mount]['image_rotation_deg'],
            'stored_upright': True, 'usd_lens': intrinsics['usd_lens'],
            'colour_look': view_colour_look(view)[1]}


def world_camera_track(eye, target):
    """Validate fixed xyz points or matching per-recorded-frame (N, 3) tracks."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    valid = eye.shape == target.shape and (eye.shape == (3,) or
              (eye.ndim == 2 and eye.shape[1] == 3 and len(eye) > 0))
    if not valid or not np.isfinite(eye).all() or not np.isfinite(target).all():
        raise ValueError('world camera needs finite xyz points or matching (frames, 3) tracks')
    if np.any(np.linalg.norm(target-eye, axis=-1) < 1e-9):
        raise ValueError('world camera eye and target must differ at every frame')
    return eye, target


def world_camera_record(eye, target, size, focal_mm=WORLD_FOCAL_MM) -> dict:
    """cameras.json entry of a fixed world camera (diagnostic view, not a dataset key)."""
    eye, target = world_camera_track(eye, target)
    if eye.ndim == 2:
        record = world_camera_record(eye[0], target[0], size, focal_mm)
        record.update(animated=True, recorded_frames=len(eye), eye_m_per_frame=eye.tolist(),
                      target_m_per_frame=target.tolist())
        return record
    width, height = (int(size[0]), int(size[1]))
    focal = focal_mm/HORIZONTAL_APERTURE_MM*width
    return {'dataset_view': False, 'resolution': [width, height],
            'K': [[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]],
            'fov_deg': field_of_view_deg(focal, (width, height)), 'eye_m': list(map(float, eye)),
            'target_m': list(map(float, target)), 'up': [0., 0., 1.]}


def cameras_record(views, size, *, parent_label=None, world_cameras=None, render=None, profile=None) -> dict:
    """The whole cameras.json: per view resolution, K, mount, extrinsics, pitch; sources and notes."""
    from .camera_mounts import camera_mounts
    profile = profile or load_nominal_profile()
    mounts = camera_mounts()
    record = {'schema_version': 1, 'calibrated': False,
              'views': {view: mount_record(view, size, parent_label=parent_label, profile=profile) for view in views},
              'intrinsics_source': {'profile': {key: profile[key] for key in ('path', 'width', 'height', 'fx', 'fy',
                                                                               'cx', 'cy')},
                                    'profile_note': profile.get('source_note'),
                                    'scaled_to_output': consistent_intrinsics(profile, size),
                                    'rendered': 'square pixels at the scaled fy (vertical field of view kept)'},
              'extrinsics_source': {'asset': 'assets/robots/g1/asset.json camera_mounts',
                                    'source': mounts.get('source'), 'head_pitch': mounts.get('head_pitch')},
              'notes': list(NOTES)}
    if world_cameras:
        record['world_cameras'] = {name: world_camera_record(eye, target, size)
                                   for name, (eye, target) in world_cameras.items()}
    if render is not None:
        record['render'] = render
    return record


def _set_lens(camera, focal_mm, width, height):
    from pxr import Gf
    camera.CreateProjectionAttr('perspective')
    camera.CreateFocalLengthAttr(float(focal_mm))
    camera.CreateHorizontalApertureAttr(HORIZONTAL_APERTURE_MM)
    camera.CreateVerticalApertureAttr(HORIZONTAL_APERTURE_MM*height/width)
    camera.CreateHorizontalApertureOffsetAttr(0.)
    camera.CreateVerticalApertureOffsetAttr(0.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*CLIPPING_RANGE_M))


def author_mount_camera(stage, parent_path: str, view: str, size, profile=None):
    """USD camera of a robot view under the torso_link display prim (it rides on the recorded torso pose)."""
    from pxr import Gf, UsdGeom
    intrinsics = render_intrinsics(size, profile)
    position, rotation = mount_pose(view)
    camera = UsdGeom.Camera.Define(stage, f'{parent_path}/{VIEW_MOUNTS[view]}_camera')
    camera.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, position)))
    x, y, z, w = rotation.as_quat()
    camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(w), float(x), float(y), float(z)))
    _set_lens(camera, intrinsics['usd_lens']['focal_length_mm'], intrinsics['width'], intrinsics['height'])
    return camera.GetPath()


def author_world_camera(stage, path: str, eye, target, size, focal_mm=WORLD_FOCAL_MM):
    """Fixed world camera at ``eye`` looking at ``target`` (z up)."""
    from pxr import Gf, UsdGeom
    camera = UsdGeom.Camera.Define(stage, path)
    look = Gf.Matrix4d(1.).SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(0., 0., 1.))
    camera.AddTransformOp().Set(look.GetInverse())
    _set_lens(camera, focal_mm, int(size[0]), int(size[1]))
    return camera.GetPath()


def author_world_camera_track(stage, path, eye, target, size, sequence):
    """World camera with one pose per recorded frame, including canonical warm-up."""
    from pxr import Gf, Usd, UsdGeom
    eye, target = world_camera_track(eye, target)
    if eye.ndim == 1:
        return author_world_camera(stage, path, eye, target, size)
    if max(sequence) >= len(eye) or min(sequence) < 0:
        raise ValueError('world camera track does not cover the render sequence')
    camera_path = author_world_camera(stage, path, eye[0], target[0], size)
    op = UsdGeom.Xformable(stage.GetPrimAtPath(camera_path)).GetOrderedXformOps()[0]
    matrices = {}
    for code, frame in enumerate(sequence):
        if frame not in matrices:
            matrices[frame] = Gf.Matrix4d(1.).SetLookAt(
                Gf.Vec3d(*map(float, eye[frame])), Gf.Vec3d(*map(float, target[frame])),
                Gf.Vec3d(0., 0., 1.)).GetInverse()
        op.Set(matrices[frame], Usd.TimeCode(code))
    return camera_path
