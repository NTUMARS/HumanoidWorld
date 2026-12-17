"""Episode-fixed visual conditions shared by live cameras, replay and previews.

Apply to the composed display stage before opening the renderer, after authoring
lights, cameras and Gaussian fields. Physics and source assets are never edited.
Normal is an exact no-op. All parameters are resolved once and embedded in episode
metadata; replay uses that snapshot rather than today's preset configuration.

The Gaussian/mesh-scan RGB gain is display-referred appearance augmentation, not
physical relighting. Camera EV is authored independently; no calibrated sensor
response is claimed. Render products retain the shared splat_render profile.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import warnings

from humanoid_newton.runtime.project_catalog import REPO_ROOT

PRESETS = ('normal', 'lighting', 'color', 'overexposure')
DEFAULT_CONFIG = REPO_ROOT / 'configs/rendering/eai_appearance_v1.json'
ALGORITHM = 'scene_appearance_v1'
METADATA_KEY = 'scene_appearance'
_MARKER = 'humanoid_scene_appearance'
_PARAMETERS = {'light_intensity_scale', 'light_temperature_k', 'scan_rgb_gain', 'camera_exposure_ev'}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _path_record(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else path.name


def _validate_parameters(preset, values):
    if not isinstance(values, dict) or set(values) != _PARAMETERS:
        raise ValueError(f'Appearance {preset} requires exactly {sorted(_PARAMETERS)}')
    gain = values['scan_rgb_gain']
    if not isinstance(gain, list) or len(gain) != 3:
        raise ValueError('Appearance scan_rgb_gain must contain three numbers')
    for key, value in [('scan_rgb_gain', v) for v in gain] + list(values.items()):
        if key == 'scan_rgb_gain' and isinstance(value, list):
            continue
        if value is None and key in ('light_temperature_k', 'camera_exposure_ev'):
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'Appearance {key} must be finite')
        if key != 'camera_exposure_ev' and value <= 0:
            raise ValueError(f'Appearance {key} must be positive')
    if preset == 'normal' and values != dict(light_intensity_scale=1., light_temperature_k=None,
                                             scan_rgb_gain=[1., 1., 1.], camera_exposure_ev=None):
        raise ValueError('The normal appearance must be an exact no-op')


def validate_appearance(record):
    """Validate the self-contained snapshot, without reading any config or assets."""
    # The preset name is whatever its configuration defined; the parameters below are
    # what actually drive the renderer, and they are still fully validated.
    if (not isinstance(record, dict) or record.get('schema_version') != 1
            or record.get('algorithm') != ALGORITHM or not isinstance(record.get('preset'), str)):
        raise ValueError('Invalid or unsupported scene appearance snapshot')
    _validate_parameters(record['preset'], record.get('parameters'))
    return record


def resolve_appearance(preset='normal', config_path=None):
    """Freeze an explicit condition without consuming layout or policy RNG streams."""
    # A configuration file supplies its own preset set, so an evaluation grid such as the
    # A10 20-condition appearance sweep is authored in configs rather than in this module.
    # With no config_path the behaviour is unchanged: the shipped four, validated as before.
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG
    payload = path.read_bytes()
    config = json.loads(payload)
    available = tuple(config.get('presets', {}))
    if (config.get('schema_version') != 1 or config.get('algorithm') != ALGORITHM
            or (config_path is None and set(available) != set(PRESETS))):
        raise ValueError(f'Invalid appearance configuration: {path}')
    if preset not in available:
        raise ValueError(f'Unknown appearance {preset!r}; choose from {available}')
    for name, parameters in config['presets'].items():
        _validate_parameters(name, parameters)
    return dict(schema_version=1, algorithm=ALGORITHM, preset=preset,
                parameters=deepcopy(config['presets'][preset]),
                config=dict(path=_path_record(path), sha256=_sha(payload)),
                scope='fixed_per_episode_shared_head_chest',
                physical_splat_relighting=False)


def add_appearance_arguments(parser):
    # choices intentionally open: --appearance-config may supply its own preset set
    # (the A10 20-condition grid). resolve_appearance still rejects an unknown name
    # against whichever configuration is in force.
    parser.add_argument('--appearance', default='normal',
                        help='Fixed live-camera appearance for this episode (default: normal)')
    parser.add_argument('--appearance-config', type=Path,
                        help='Preset JSON; resolved parameters are recorded for replay')


def appearance_from_args(args):
    return resolve_appearance(args.appearance, args.appearance_config)


def appearance_metadata(metadata, record):
    """Add display-only provenance to a metadata copy; never mutate the live scene."""
    if record is None:
        return metadata
    validate_appearance(record)
    result = dict(metadata)
    result[METADATA_KEY] = deepcopy(record)
    return result


def write_appearance_record(directory, record):
    from humanoid_newton.collect.recorder import write_json
    validate_appearance(record)
    write_json(Path(directory) / 'appearance.json', record)


def _atomic_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and _sha(path.read_bytes()) == _sha(payload):
        return
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _grade_emissive(stage, gain, output, report):
    """Bake connected scan textures: OVRTX ignores UsdUVTexture scale/bias.

    Cache keys include source bytes, RGB gain and algorithm. References and
    receipts are relocatable. Alpha is preserved, as are all source files.
    """
    import numpy as np
    from PIL import Image
    from pxr import Gf, Sdf
    seen = set()
    for prim in stage.Traverse():
        emissive = prim.GetAttribute('inputs:emissiveColor')
        if not emissive:
            continue
        connections = emissive.GetConnections()
        if not connections and emissive.HasAuthoredValueOpinion():
            # Snapshot before authoring: the first root-layer sample masks all
            # samples in weaker layers, including ones we have not visited yet.
            samples = [(None, emissive.Get())] + [(t, emissive.Get(t)) for t in emissive.GetTimeSamples()]
            for time, value in samples:
                if value is not None:
                    result = Gf.Vec3f(*(np.asarray(value, dtype=np.float32) * gain).tolist())
                    emissive.Set(result) if time is None else emissive.Set(result, time)
            continue
        for connection in connections:
            shader = stage.GetPrimAtPath(connection.GetPrimPath())
            if str(shader.GetPath()) in seen:
                continue
            seen.add(str(shader.GetPath()))
            shader_id = shader.GetAttribute('info:id')
            texture = shader.GetAttribute('inputs:file')
            if not shader_id or shader_id.Get() != 'UsdUVTexture' or not texture:
                report['notices'].append(f'Unchanged unsupported emissive connection: {connection}')
                continue
            asset = texture.Get()
            if not asset or not asset.resolvedPath:
                raise FileNotFoundError(f'Unresolved emissive texture: {shader.GetPath()}')
            source = Path(asset.resolvedPath)
            payload = source.read_bytes()
            source_hash = _sha(payload)
            key = _sha(_json([ALGORITHM, source_hash, gain.tolist()]).encode())
            destination = output / 'appearance_textures' / (key + '.png')
            with Image.open(io.BytesIO(payload)) as image:
                rgba = np.asarray(image.convert('RGBA')).copy()
            rgba[..., :3] = np.clip(rgba[..., :3].astype(np.float32) * gain, 0, 255).astype(np.uint8)
            encoded = io.BytesIO()
            Image.fromarray(rgba).save(encoded, format='PNG')
            _atomic_bytes(destination, encoded.getvalue())
            layer_dir = Path(stage.GetRootLayer().realPath).parent if stage.GetRootLayer().realPath else output
            # An anonymous layer has no anchor; use an absolute derived path only for in-memory callers.
            reference = (os.path.relpath(destination, layer_dir) if stage.GetRootLayer().realPath
                         else str(destination.resolve()))
            texture.Set(Sdf.AssetPath(reference))
            report['textures'].append(dict(source=_path_record(source), source_sha256=source_hash,
                                           derived=str(destination.relative_to(output)),
                                           derived_sha256=_sha(encoded.getvalue())))


def apply_scene_appearance(stage, record, output_dir):
    """Apply once to a fresh display stage. Missing/normal records author nothing.

    Time-sampled SH fields are handled as well as static fields. Do not call this
    on the physics stage, or update appearance parameters during a running episode.
    """
    if record is None:
        return None
    validate_appearance(record)
    report = dict(appearance=deepcopy(record), lights=0, cameras=0, gaussian_fields=0,
                  textures=[], notices=[])
    from pxr import Usd, UsdGeom, UsdLux, Vt
    import numpy as np
    output = Path(output_dir).resolve()
    identity = _sha(_json(record).encode())
    existing = stage.GetRootLayer().customLayerData.get(_MARKER)
    if existing:
        previous = json.loads(existing)
        if previous['identity'] != identity:
            raise ValueError('Appearance already applied; build a fresh display stage to change conditions')
        return previous['report']
    if record['preset'] == 'normal':
        return report
    values = record['parameters']
    gain = np.asarray(values['scan_rgb_gain'], np.float32)
    with Usd.EditContext(stage, stage.GetRootLayer()):
        if not np.array_equal(gain, np.ones(3, np.float32)):
            _grade_emissive(stage, gain, output, report)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI):
                light = UsdLux.LightAPI(prim)
                intensity = light.GetIntensityAttr().Get()
                light.CreateIntensityAttr(float(intensity) * values['light_intensity_scale'])
                if values['light_temperature_k'] is not None:
                    light.CreateEnableColorTemperatureAttr(True)
                    light.CreateColorTemperatureAttr(values['light_temperature_k'])
                report['lights'] += 1
            if prim.IsA(UsdGeom.Camera) and values['camera_exposure_ev'] is not None:
                camera = UsdGeom.Camera(prim)
                camera.CreateExposureAttr(float(camera.GetExposureAttr().Get() or 0.)
                                          + values['camera_exposure_ev'])
                report['cameras'] += 1
            if prim.GetTypeName() == 'ParticleField3DGaussianSplat':
                attr = prim.GetAttribute('radiance:sphericalHarmonicsCoefficients')
                bands = (int(prim.GetAttribute('radiance:sphericalHarmonicsDegree').Get()) + 1) ** 2
                samples = [(None, attr.Get())] + [(t, attr.Get(t)) for t in attr.GetTimeSamples()]
                for time, data in samples:
                    if data is None:
                        continue
                    sh = np.asarray(data, dtype=np.float32).reshape(-1, bands, 3)
                    graded = sh * gain
                    graded[:, 0, :] += .5 * (gain - 1.) / .28209479177387814
                    result = Vt.Vec3fArray.FromNumpy(graded.reshape(-1, 3))
                    attr.Set(result) if time is None else attr.Set(result, time)
                report['gaussian_fields'] += 1
        data = dict(stage.GetRootLayer().customLayerData)
        data[_MARKER] = _json(dict(identity=identity, report=report))
        stage.GetRootLayer().customLayerData = data
    _atomic_bytes(output / 'appearance_application.json', (_json(report) + '\n').encode())
    for notice in report['notices']:
        warnings.warn(notice, RuntimeWarning, stacklevel=2)
    return report
