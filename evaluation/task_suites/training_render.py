"""Recreate the V4 observation stage from the recorded camera metadata."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

PROFILE_FILE = Path(__file__).with_name('training_render_profiles.json')
ASSET_HASH_FILE = Path(__file__).with_name('training_asset_hashes.json')


def training_profile(task):
    return json.loads(PROFILE_FILE.read_text(encoding='utf-8'))[task]


@lru_cache(maxsize=32)
def _sha256(path, size, mtime):
    if path.suffix in ('.usda', '.json', '.xml'):
        return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_file(path, expected):
    info = path.stat()
    observed = _sha256(path, info.st_size, info.st_mtime_ns)
    if observed != expected:
        raise ValueError(f'Training asset checksum mismatch for {path}: {observed}, expected {expected}')
    return observed


def validate_assets(task, cases=None):
    from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, asset_manifest

    profile = training_profile(task)
    lock = json.loads(ASSET_HASH_FILE.read_text(encoding='utf-8'))
    relevant = lock['common'] | lock[task]
    background = profile['background_profile']
    if cases is None or any(case['category'] != 'E' for case in cases):
        check_file(asset_file(background['background_asset'], background['background_field']), background['sha256'])
        for overlay in background.get('overlay_layers', []):
            check_file(REPO_ROOT / overlay['path'], overlay['sha256'])
        relevant.update(lock['training_room'])
    for relative, digest in relevant.items():
        check_file(REPO_ROOT / relative, digest)
    scales = asset_manifest('model:sonic:v1.1')['motor_gain_scales']
    if scales != profile['motor_gain_scales']:
        raise ValueError(f'{task} training SONIC gain scales differ from the installed model: {scales}')
    if 'robot_display' in profile:
        check_file(asset_file('robot:g1', 'display_usd'), profile['robot_display']['sha256'])
    if 'camera_look' in profile:
        for relative, digest in profile['camera_look']['files'].items():
            check_file(REPO_ROOT / relative, digest)


def render_metadata(task, metadata):
    from humanoid_newton.runtime.project_catalog import asset_file

    profile = training_profile(task)
    result = dict(metadata, scene=deepcopy(metadata['scene']))
    # The recorded scene owns lighting and adapters. Current YAML display
    # overrides would otherwise silently replace those values at stage build.
    result.pop('task_id', None)
    scene = result['scene']
    background = profile['background_profile']
    if scene.get('background_asset') == background['background_asset']:
        path = asset_file(background['background_asset'], background['background_field'])
        check_file(path, background['sha256'])
        scene['background_field'] = background['background_field']
        overlays = []
        for overlay in background.get('overlay_layers', []):
            from humanoid_newton.runtime.project_catalog import REPO_ROOT
            check_file(REPO_ROOT / overlay['path'], overlay['sha256'])
            overlays.append(overlay['path'])
        if overlays:  # the task's training look on the shared background, weaker than any recorded overlay
            display = dict(result.get('display_conditions') or {})
            display['overlay_layers'] = [*display.get('overlay_layers', []), *overlays]
            result['display_conditions'] = display
        fill = profile['visibility_profile']['fill']
        lights = [light for light in scene.get('area_lights', []) if light['name'] != fill['name']]
        scene['area_lights'] = [*lights, fill]
    return result


def verify_display(stage, task):
    from humanoid_newton.runtime.project_catalog import asset_file

    display = training_profile(task).get('robot_display')
    if display is None:
        return
    path = asset_file('robot:g1', 'display_usd').resolve()
    if not any(layer.realPath and Path(layer.realPath).resolve() == path for layer in stage.GetUsedLayers()):
        raise RuntimeError(f'The live stage did not load the recorded robot display: {path}')
    check_file(path, display['sha256'])


def apply_cameras(stage, products, task):
    import numpy as np
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    from humanoid_newton.rendering.robot_cameras import USD_TO_OPENCV

    views = training_profile(task)['views']
    for view, product in zip(('ego_view', 'chest'), products, strict=True):
        recorded = views[view]
        camera_path, = stage.GetPrimAtPath(product).GetRelationship('camera').GetTargets()
        camera = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
        transform = np.asarray(recorded['extrinsics']['T_parent_camera'], dtype=float)
        x, y, z, w = Rotation.from_matrix(transform[:3, :3] @ USD_TO_OPENCV).as_quat()
        ops = {op.GetOpType(): op for op in UsdGeom.Xformable(camera).GetOrderedXformOps()}
        ops[UsdGeom.XformOp.TypeTranslate].Set(Gf.Vec3d(*map(float, transform[:3, 3])))
        ops[UsdGeom.XformOp.TypeOrient].Set(Gf.Quatd(float(w), float(x), float(y), float(z)))
        lens = recorded['usd_lens']
        camera.GetFocalLengthAttr().Set(lens['focal_length_mm'])
        camera.GetHorizontalApertureAttr().Set(lens['horizontal_aperture_mm'])
        camera.GetVerticalApertureAttr().Set(lens['vertical_aperture_mm'])
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(*lens['clipping_range_m']))
    stage.GetRootLayer().Save()


def training_color(task):
    import numpy as np
    from humanoid_newton.runtime.project_catalog import REPO_ROOT

    look = training_profile(task)['camera_look']
    tables = {}
    for relative, digest in look['files'].items():
        path = REPO_ROOT / relative
        check_file(path, digest)
        with np.load(path, allow_pickle=False) as values:
            tables[path.stem.removesuffix('_lut')] = np.array([
                np.interp(np.arange(256), values[f'{channel}_sim'], values[f'{channel}_real'])
                for channel in 'RGB'
            ]).round().clip(0, 255).astype(np.uint8)
    if look.get('chest_uses_head_color_mapping'):
        tables['chest'] = tables['ego_view']

    def transform(view, rgb):
        return tables[view][np.arange(3), rgb]

    return transform



def recorded_robot_display(task):
    """Use the archive's fingerprinted display for the corresponding V4 task."""
    import mujoco
    from pxr import Sdf
    from unittest.mock import patch
    from humanoid_newton.rendering import robot_visual_cache
    from humanoid_newton.runtime.project_catalog import asset_file

    profile = training_profile(task)['robot_display']
    path = asset_file('robot:g1', 'display_usd').resolve()
    check_file(path, profile['sha256'])

    def load_archive(mjcf):
        layer = Sdf.Layer.FindOrOpen(str(path))
        record = json.loads(layer.customLayerData[robot_visual_cache.DISPLAY_RECORD])
        robot = mujoco.MjModel.from_xml_path(str(mjcf))
        names = [robot.body(index).name for index in range(1, robot.nbody)]
        if record['body_names'] != names or layer.defaultPrim != robot_visual_cache.LAYER_ROOT.lstrip('/'):
            raise ValueError(f'Recorded display does not match the evaluation MJCF: {path}')
        return path, names

    return patch.object(robot_visual_cache, 'registered_display_layer', load_archive)
