"""Episode-fixed, display-only evaluation conditions for the live policy cameras (A10 generalization).

Applied once to a freshly built display stage (``episode_render.build_stage`` output) before the
renderer opens it, after ``scene_appearance``. Physics, the recorded scene and source assets are
never touched: every object added here exists only in the render stage, so it has no collision and
no effect on the rollout other than what the cameras see. An absent or empty spec authors nothing.

Spec (all keys optional)::

    {"lights": {"intensity_scale": 1.0,            # every UsdLux light except the dome
                "temperature_k": 4200,             # every UsdLux light except the dome
                "dome_intensity_scale": 0.4,       # dome lights only
                "main_light": {"name": "downlight_07" | "nearest_xy_m": [x, y],
                               "offset_m": [dx, dy, dz], "intensity_scale": 2.0,
                               "temperature_k": 3200}},
     "distractors": [{"name": "chair_a", "asset_id": "object:project:...",
                      "position_xy_m": [x, y], "yaw_deg": 30, "scale": 1.0}],
     "floor_overlay": {"texture": "assets/materials/.../diff.jpg",   # repo-relative
                       "center_xy_m": [x, y], "size_m": [lx, ly], "yaw_deg": 0,
                       "repeat_m": 1.0, "z_m": 0.004, "roughness": 0.6, "tint": [1, 1, 1]},
     "camera_pitch_deg": {"head": -12.0, "chest": -12.0},      # negative = look further down
     "overlay_layers": ["assets/bundles/user/.../look.usdc"]}  # repo-relative USD layers, strongest first

``overlay_layers`` copies every opinion of the named layers into the stage's root layer (so they win over the
built stage; the first layer wins over later ones). ``episode_render.build_stage`` applies them before
``scene_appearance`` (whose splat grading then acts on the overlaid colours) and marks the root layer, so this
function skips them on such a stage; on any other stage they are applied first here. Use: the fixed render look a dataset was
recorded with, e.g. task A29's black-marble replay (its lights and the wall-corrected splat colours, which only fit
the background field the layer was made for).
Distractors are referenced from their registered USD (``newton_usd``, else ``usd``), placed with their
lowest point on the floor (z = 0), and their own lights are deactivated. The camera pitch rotates the
mount about the torso-frame horizontal axis perpendicular to the view direction, so it means the same
thing for the head camera and for the chest camera (whose image is stored rotated 180 degrees).
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

METADATA_KEY = 'display_conditions'
OVERLAY_MARKER = 'humanoid_display_overlay_layers'
ROOT = '/World/envs/env_0'
CAMERA_PRIMS = dict(head='head_camera', chest='chest_camera')
_KEYS = {'a12_visual', 'lights', 'distractors', 'floor_overlay', 'camera_pitch_deg', 'overlay_layers', 'note'}


def _finite(values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def validate_display_conditions(spec):
    """Structural checks without opening any asset."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) - _KEYS:
        raise ValueError(f'display conditions take {sorted(_KEYS)}: {spec}')
    lights = spec.get('lights', {})
    if not isinstance(lights, dict) or set(lights) - {'intensity_scale', 'temperature_k', 'dome_intensity_scale', 'main_light'}:
        raise ValueError(f'invalid lights condition: {lights}')
    for key in ('intensity_scale', 'temperature_k', 'dome_intensity_scale'):
        if key in lights and not (_finite([lights[key]]) and lights[key] > 0):
            raise ValueError(f'lights.{key} must be a positive number')
    main = lights.get('main_light')
    if main is not None:
        if (not isinstance(main, dict) or set(main) - {'name', 'nearest_xy_m', 'offset_m', 'intensity_scale', 'temperature_k'}
                or ('name' in main) == ('nearest_xy_m' in main)):
            raise ValueError(f'main_light needs exactly one of name / nearest_xy_m: {main}')
        if 'offset_m' in main and not (len(main['offset_m']) == 3 and _finite(main['offset_m'])):
            raise ValueError('main_light.offset_m must be three numbers')
    for item in spec.get('distractors', []):
        if (not isinstance(item, dict) or set(item) - {'name', 'asset_id', 'position_xy_m', 'yaw_deg', 'scale'}
                or not {'name', 'asset_id', 'position_xy_m'} <= set(item)
                or not item['name'].replace('_', '').isalnum()
                or not (len(item['position_xy_m']) == 2 and _finite(item['position_xy_m']))):
            raise ValueError(f'invalid distractor: {item}')
        if not (_finite([item.get('scale', 1.)]) and item.get('scale', 1.) > 0):
            raise ValueError(f'distractor scale must be positive: {item}')
    floor = spec.get('floor_overlay')
    if floor is not None:
        if (not isinstance(floor, dict) or set(floor) - {'texture', 'center_xy_m', 'size_m', 'yaw_deg', 'repeat_m', 'z_m', 'roughness', 'tint'}
                or not {'texture', 'center_xy_m', 'size_m'} <= set(floor)):
            raise ValueError(f'invalid floor_overlay: {floor}')
    layers = spec.get('overlay_layers', [])
    if not isinstance(layers, list) or not all(isinstance(v, str) and v for v in layers):
        raise ValueError(f'overlay_layers is a list of USD layer paths: {layers}')
    pitch = spec.get('camera_pitch_deg', {})
    if not isinstance(pitch, dict) or set(pitch) - set(CAMERA_PRIMS) or not _finite(list(pitch.values())):
        raise ValueError(f'camera_pitch_deg maps head/chest to degrees: {pitch}')
    return spec


def _world_translation(prim):
    from pxr import Usd, UsdGeom
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(matrix.ExtractTranslation(), float)


def _set_local_matrix(prim, matrix):
    from pxr import Gf, UsdGeom
    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    xformable.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(matrix.tolist()))


def _local_matrix(prim):
    from pxr import Usd, UsdGeom
    return np.array(UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default()), float)


def _apply_lights(stage, spec, report):
    from pxr import UsdLux
    lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
    domes = [p for p in lights if p.IsA(UsdLux.DomeLight)]
    others = [p for p in lights if not p.IsA(UsdLux.DomeLight)]
    for prim in others:
        light = UsdLux.LightAPI(prim)
        if 'intensity_scale' in spec:
            light.CreateIntensityAttr(float(light.GetIntensityAttr().Get()) * spec['intensity_scale'])
        if 'temperature_k' in spec:
            light.CreateEnableColorTemperatureAttr(True)
            light.CreateColorTemperatureAttr(float(spec['temperature_k']))
    for prim in domes:
        if 'dome_intensity_scale' in spec:
            light = UsdLux.LightAPI(prim)
            light.CreateIntensityAttr(float(light.GetIntensityAttr().Get()) * spec['dome_intensity_scale'])
    report['lights'] = dict(scaled=len(others), domes=len(domes))
    main = spec.get('main_light')
    if main is None:
        return
    if 'name' in main:
        chosen = [p for p in others if p.GetName() == main['name']]
        if len(chosen) != 1:
            raise ValueError(f"main light {main['name']!r} not found among {len(others)} lights")
        prim = chosen[0]
    else:
        if not others:
            raise ValueError('no non-dome light to choose a main light from')
        target = np.asarray(main['nearest_xy_m'], float)
        prim = min(others, key=lambda p: float(np.linalg.norm(_world_translation(p)[:2] - target)))
    before = _world_translation(prim)
    if 'offset_m' in main:
        local = _local_matrix(prim)  # USD row-vector convention: translation in the last row
        local[3, :3] += np.asarray(main['offset_m'], float)
        _set_local_matrix(prim, local)
    light = UsdLux.LightAPI(prim)
    if 'intensity_scale' in main:
        light.CreateIntensityAttr(float(light.GetIntensityAttr().Get()) * main['intensity_scale'])
    if 'temperature_k' in main:
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(float(main['temperature_k']))
    report['main_light'] = dict(path=str(prim.GetPath()), position_before_m=before.tolist(),
                                position_after_m=_world_translation(prim).tolist(),
                                intensity=float(light.GetIntensityAttr().Get()),
                                temperature_k=float(light.GetColorTemperatureAttr().Get()))


def _apply_distractors(stage, items, report):
    from pxr import Gf, Usd, UsdGeom, UsdLux
    from humanoid_newton.runtime.project_catalog import asset_manifest, asset_file
    from humanoid_newton.engine.scene_objects import type_group_prims
    placed = []
    for item in items:
        files = asset_manifest(item['asset_id'])['files']
        field = next((k for k in ('newton_usd', 'usd', 'visual_usd') if k in files), None)
        if field is None:
            raise ValueError(f"distractor {item['asset_id']} has no registered USD")
        source = asset_file(item['asset_id'], field)
        path = f"{ROOT}/a10_display_distractors/{item['name']}"
        xform = UsdGeom.Xform.Define(stage, path)
        from pxr import Sdf
        layer = Sdf.Layer.FindOrOpen(str(source))
        if layer is not None and not layer.defaultPrim and layer.rootPrims:
            # asset without defaultPrim: reference its first root prim explicitly
            xform.GetPrim().GetReferences().AddReference(str(source), layer.rootPrims[0].path)
        else:
            xform.GetPrim().GetReferences().AddReference(str(source))
        type_group_prims(xform.GetPrim())
        for prim in Usd.PrimRange(xform.GetPrim()):
            if prim.HasAPI(UsdLux.LightAPI):
                prim.SetActive(False)
        scale = float(item.get('scale', 1.))
        x, y = map(float, item['position_xy_m'])
        ops = UsdGeom.Xformable(xform)
        translate = ops.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        translate.Set(Gf.Vec3d(x, y, 0.))
        ops.AddRotateZOp().Set(float(item.get('yaw_deg', 0.)))
        if scale != 1.:
            ops.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        box = cache.ComputeWorldBound(xform.GetPrim()).ComputeAlignedRange()
        if box.IsEmpty():
            raise ValueError(f"distractor {item['name']} has no renderable geometry: {source}")
        lowest = float(box.GetMin()[2])
        translate.Set(Gf.Vec3d(x, y, -lowest))  # rest its lowest point on the floor
        low, high = np.array(box.GetMin()), np.array(box.GetMax())
        low[2] -= lowest
        high[2] -= lowest
        placed.append(dict(name=item['name'], asset_id=item['asset_id'], source=str(source),
                           world_bounds_m=[low.tolist(), high.tolist()]))
    report['distractors'] = placed


def _apply_floor_overlay(stage, spec, output, report):
    import os
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    texture = (Path(REPO_ROOT) / spec['texture']).resolve()
    if not texture.is_file():
        raise FileNotFoundError(texture)
    cx, cy = map(float, spec['center_xy_m'])
    lx, ly = map(float, spec['size_m'])
    yaw = math.radians(float(spec.get('yaw_deg', 0.)))
    repeat = float(spec.get('repeat_m', 1.))
    z = float(spec.get('z_m', .004))
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(-lx / 2, -ly / 2), (lx / 2, -ly / 2), (lx / 2, ly / 2), (-lx / 2, ly / 2)]
    points = [Gf.Vec3f(cx + c * u - s * v, cy + s * u + c * v, z) for u, v in corners]
    path = f'{ROOT}/a10_display_floor'
    mesh = UsdGeom.Mesh.Define(stage, path + '/overlay')
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(False)
    mesh.CreateExtentAttr([Gf.Vec3f(min(p[0] for p in points), min(p[1] for p in points), z),
                           Gf.Vec3f(max(p[0] for p in points), max(p[1] for p in points), z)])
    uv = [Gf.Vec2f(u / repeat, v / repeat) for u, v in corners]
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.vertex).Set(uv)
    material = UsdShade.Material.Define(stage, path + '/material')
    surface = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('surface'))
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(spec.get('roughness', .6)))
    surface.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('uv'))
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    image = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('diffuse'))
    image.CreateIdAttr('UsdUVTexture')
    layer_dir = Path(stage.GetRootLayer().realPath).parent if stage.GetRootLayer().realPath else None
    reference = os.path.relpath(texture, layer_dir) if layer_dir else str(texture)
    image.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(reference))
    image.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    image.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    image.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    tint = [float(v) for v in spec.get('tint', [1., 1., 1.])]
    if tint != [1., 1., 1.]:
        image.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.))
    image.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    image.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), 'rgb')
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    report['floor_overlay'] = dict(texture=str(texture), corners_m=[list(map(float, p)) for p in points])


def _apply_camera_pitch(stage, pitch, report):
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation
    cameras = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)}
    done = {}
    for view, degrees in pitch.items():
        name = CAMERA_PRIMS[view]
        prim = cameras.get(name)
        if prim is None:
            raise ValueError(f'camera prim {name} not found on the display stage')
        row = _local_matrix(prim)            # row-vector: p_parent = p_local @ row
        column = row.T                       # column-vector: p_parent = column @ p_local
        view_dir = column[:3, :3] @ np.array([0., 0., -1.])
        axis = np.cross(view_dir, np.array([0., 0., 1.]))  # rotating +angle about it lifts the view
        if np.linalg.norm(axis) < 1e-6:
            raise ValueError(f'{name} looks straight up/down; pitch axis undefined')
        axis /= np.linalg.norm(axis)
        # Rodrigues: +angle about (view x up) moves the view toward up, so a negative pitch looks down.
        rotation = Rotation.from_rotvec(math.radians(float(degrees)) * axis).as_matrix()
        column[:3, :3] = rotation @ column[:3, :3]
        _set_local_matrix(prim, column.T)
        after = column[:3, :3] @ np.array([0., 0., -1.])
        done[view] = dict(prim=str(prim.GetPath()), pitch_deg=float(degrees),
                          view_elevation_before_deg=math.degrees(math.asin(np.clip(view_dir[2], -1, 1))),
                          view_elevation_after_deg=math.degrees(math.asin(np.clip(after[2], -1, 1))))
    report['camera_pitch'] = done


def apply_overlay_layers(stage, layers, report):
    """Copy each layer's prim and attribute opinions into the root layer; earlier layers win (applied last)."""
    from pxr import Sdf, Usd
    repo = Path(__file__).resolve().parents[3]
    root, done = stage.GetRootLayer(), []
    for name in reversed(layers):
        path = Path(name) if Path(name).is_absolute() else repo/name
        Usd.Stage.Open(str(path))  # registers the USD file formats before the Sdf layer is opened
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            raise FileNotFoundError(f'overlay layer not found: {path}')
        counts = dict(prims=0, attributes=0)

        def copy(spec):
            if root.GetPrimAtPath(spec.path) is None:
                Sdf.CreatePrimInLayer(root, spec.path)
            target = root.GetPrimAtPath(spec.path)
            if spec.specifier == Sdf.SpecifierDef:
                target.specifier = Sdf.SpecifierDef
                if spec.typeName:
                    target.typeName = spec.typeName
                counts['prims'] += 1
            for attribute in spec.attributes:
                if attribute.default is None:
                    continue
                existing = target.attributes.get(attribute.name)
                if existing is None:
                    existing = Sdf.AttributeSpec(target, attribute.name, attribute.typeName, attribute.variability)
                existing.default = attribute.default
                counts['attributes'] += 1
            for child in spec.nameChildren:
                copy(child)
        for prim in layer.rootPrims:
            copy(prim)
        done.append(dict(layer=str(path), **counts))
    report['overlay_layers'] = done[::-1]
    data = dict(root.customLayerData)
    data[OVERLAY_MARKER] = '\n'.join(str(v) for v in layers)  # a string: crate (.usdc) layers cannot store lists
    root.customLayerData = data


def apply_display_conditions(stage, spec, output_dir=None):
    """Author ``spec`` on the display ``stage`` (call before saving it for the renderer)."""
    if not spec:
        return None
    validate_display_conditions(spec)
    from pxr import Usd
    report = dict(spec=deepcopy(spec))
    if spec.get('overlay_layers'):
        if OVERLAY_MARKER in stage.GetRootLayer().customLayerData:
            report['overlay_layers'] = 'applied by episode_render.build_stage before scene_appearance'
        else:
            apply_overlay_layers(stage, spec['overlay_layers'], report)
    with Usd.EditContext(stage, stage.GetRootLayer()):
        if spec.get('a12_visual'):
            from .a12_visual import apply
            apply(stage, spec['a12_visual'], report)
        if spec.get('lights'):
            _apply_lights(stage, spec['lights'], report)
        if spec.get('distractors'):
            _apply_distractors(stage, spec['distractors'], report)
        if spec.get('floor_overlay'):
            _apply_floor_overlay(stage, spec['floor_overlay'], output_dir, report)
        if spec.get('camera_pitch_deg'):
            _apply_camera_pitch(stage, spec['camera_pitch_deg'], report)
    if output_dir is not None:
        Path(output_dir, 'display_conditions_application.json').write_text(json.dumps(report, indent=1) + '\n')
    return report
